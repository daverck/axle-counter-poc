"""Resilient MQTT publisher with SQLite store-and-forward outbox, LWT, and TLS support."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from axle_counter.models import MqttConfig, PassageEvent, _read_env_field_value
from axle_counter.schemas import MqttHealthPayload, MqttPassagePayload


@dataclass
class OutboxMessage:
    id: int
    topic: str
    payload: str
    qos: int
    retain: bool
    created_utc: str


class MqttOutbox:
    """Crash-safe, thread-safe SQLite FIFO queue for offline MQTT store-and-forward."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    qos INTEGER NOT NULL DEFAULT 1,
                    retain INTEGER NOT NULL DEFAULT 0,
                    created_utc TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def enqueue(self, topic: str, payload: str, qos: int = 1, retain: bool = False) -> int:
        now_utc = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO outbox (topic, payload, qos, retain, created_utc) VALUES (?, ?, ?, ?, ?)",
                (topic, payload, int(qos), 1 if retain else 0, now_utc),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def peek_batch(self, limit: int = 50) -> list[OutboxMessage]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, topic, payload, qos, retain, created_utc FROM outbox ORDER BY id ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            OutboxMessage(
                id=int(r[0]),
                topic=str(r[1]),
                payload=str(r[2]),
                qos=int(r[3]),
                retain=bool(r[4]),
                created_utc=str(r[5]),
            )
            for r in rows
        ]

    def delete(self, msg_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM outbox WHERE id = ?", (int(msg_id),))
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM outbox").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _default_paho_client(client_id: str) -> Any:
    import paho.mqtt.client as mqtt

    return mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)


class MqttPublisher:
    """MQTT client wrapper with LWT, TLS, env-var auth, and automatic outbox flush on reconnect."""

    def __init__(
        self,
        config: MqttConfig,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config
        self.outbox = MqttOutbox(config.outbox_db)
        self._connected = threading.Event()
        self._flush_lock = threading.Lock()
        self._closed = False

        factory = client_factory or _default_paho_client
        self._client = factory(config.client_id)

        # Configure Last Will & Testament (LWT) so backend detects unexpected power/network loss
        lwt_model = MqttHealthPayload(
            sensor_id=config.client_id,
            client_id=config.client_id,
            technology=config.technology,  # type: ignore[arg-type]
            status="offline",
        )
        self._client.will_set(
            config.topic_health,
            payload=lwt_model.model_dump_json(exclude_none=True),
            qos=1,
            retain=True,
        )

        # Load credentials strictly from environment variables (or gitignored .env.field)
        username = (
            (os.environ.get(config.username_env, "").strip() or _read_env_field_value(config.username_env))
            if config.username_env
            else ""
        )
        password = (
            (os.environ.get(config.password_env, "") or _read_env_field_value(config.password_env))
            if config.password_env
            else ""
        )
        if username:
            self._client.username_pw_set(username, password or None)

        # Optional TLS
        if config.tls_enabled:
            ca_certs = config.tls_ca_certs.strip() or None
            self._client.tls_set(ca_certs=ca_certs)
            if config.tls_insecure:
                self._client.tls_insecure_set(True)

        if hasattr(self._client, "reconnect_delay_set"):
            self._client.reconnect_delay_set(min_delay=2, max_delay=60)

        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect

    def _on_connect(self, _client: Any, _userdata: Any, _flags: Any, reason_code: Any, _properties: Any = None) -> None:
        rc = getattr(reason_code, "value", reason_code)
        if rc == 0:
            self._connected.set()
            # Flush queued offline passages on a helper thread so paho's network callback stays unblocked
            threading.Thread(target=self.flush_outbox, name="axle-mqtt-flush", daemon=True).start()
        else:
            self._connected.clear()

    def _on_disconnect(
        self,
        _client: Any,
        _userdata: Any,
        _disconnect_flags: Any = None,
        _reason_code: Any = None,
        _properties: Any = None,
    ) -> None:
        self._connected.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected.is_set()

    def start(self) -> None:
        """Start background MQTT network loop without blocking if broker is temporarily offline."""
        try:
            self._client.connect_async(
                self.config.broker_host,
                int(self.config.broker_port),
                keepalive=int(self.config.keepalive_seconds),
            )
            self._client.loop_start()
        except Exception as exc:  # pragma: no cover - defensive guard for misconfigured hosts
            print(f"[watch/mqtt] Failed to start MQTT loop ({exc}); messages will spool locally.", flush=True)

    def publish_passage(self, event: PassageEvent, *, ntp_synced: bool | None = None) -> int:
        """Validate with Pydantic, persist to SQLite outbox, and flush immediately if connected."""
        model = MqttPassagePayload(
            sensor_id=event.sensor_id or self.config.client_id,
            client_id=self.config.client_id,
            technology=self.config.technology,  # type: ignore[arg-type]
            passage_id=event.passage_id,
            timestamp_utc=event.timestamp_utc,  # type: ignore[arg-type]
            axle_count=event.axle_count,
            direction=event.direction,  # type: ignore[arg-type]
            backend=event.backend,
            duration_seconds=event.duration_seconds,
            ntp_synced=ntp_synced,
            clip_name=Path(event.clip_path).name if event.clip_path else "",
        )
        msg_id = self.outbox.enqueue(
            topic=self.config.topic_passages,
            payload=model.model_dump_json(),
            qos=self.config.qos,
            retain=False,
        )
        if self.is_connected:
            self.flush_outbox()
        return msg_id

    def flush_outbox(self, *, timeout: float = 5.0) -> int:
        """Publish pending SQLite outbox messages in FIFO order, deleting each only after broker ACK."""
        if self._closed or not self.is_connected:
            return 0
        flushed = 0
        with self._flush_lock:
            while not self._closed and self.is_connected:
                batch = self.outbox.peek_batch(limit=50)
                if not batch:
                    break
                for msg in batch:
                    if self._closed or not self.is_connected:
                        return flushed
                    try:
                        info = self._client.publish(msg.topic, payload=msg.payload, qos=msg.qos, retain=msg.retain)
                        if hasattr(info, "rc") and info.rc != 0:
                            return flushed
                        if hasattr(info, "wait_for_publish"):
                            info.wait_for_publish(timeout=timeout)
                        if hasattr(info, "is_published") and not info.is_published():
                            return flushed
                    except Exception:
                        return flushed
                    self.outbox.delete(msg.id)
                    flushed += 1
        return flushed

    def publish_health(self, health_payload: dict[str, Any], *, retain: bool = True) -> bool:
        """Validate with Pydantic and publish latest health snapshot directly (not spooled in outbox)."""
        if self._closed or not self.is_connected:
            return False
        model = MqttHealthPayload(
            sensor_id=self.config.client_id,
            client_id=self.config.client_id,
            technology=self.config.technology,  # type: ignore[arg-type]
            **health_payload,
        )
        try:
            info = self._client.publish(
                self.config.topic_health,
                payload=model.model_dump_json(exclude_none=True),
                qos=self.config.qos,
                retain=retain,
            )
            return getattr(info, "rc", 0) == 0
        except Exception:
            return False

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "connected": self.is_connected,
            "queued_messages": self.outbox.count(),
            "broker": f"{self.config.broker_host}:{self.config.broker_port}",
            "technology": self.config.technology,
            "topic_passages": self.config.topic_passages,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._client.disconnect()
        except Exception:
            pass
        try:
            self._client.loop_stop()
        except Exception:
            pass
        self.outbox.close()
