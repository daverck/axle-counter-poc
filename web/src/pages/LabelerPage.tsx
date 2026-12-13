import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AppBar } from '../components/AppBar';
import { LoadingOverlay } from '../components/LoadingOverlay';
import type { Box, DatasetInfo, FrameItem, StudioRoute } from '../types';

interface LabelerPageProps {
  onNavigate: (route: StudioRoute) => void;
  onToast: (message: string, color?: string) => void;
  onOpenShortcuts: () => void;
}

const PALETTE = ['#22c55e', '#38bdf8', '#f97316', '#e879f9', '#facc15', '#fb7185', '#2dd4bf'];

type FilterMode = 'all' | 'prelabeled' | 'unlabeled' | 'labeled';
type SplitMode = 'block' | 'random' | 'group';

export function LabelerPage({ onNavigate, onToast, onOpenShortcuts }: LabelerPageProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [datasets, setDatasets] = useState<Record<string, DatasetInfo>>({});
  const [activeDataset, setActiveDataset] = useState('');
  const [activeSplit, setActiveSplit] = useState('');
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [allImages, setAllImages] = useState<FrameItem[]>([]);
  const [idx, setIdx] = useState(0);
  const [activeClassId, setActiveClassId] = useState(0);
  const [drawOnlyMode, setDrawOnlyMode] = useState(false);
  const [wheelOnlyMode, setWheelOnlyMode] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [boxCount, setBoxCount] = useState(0);
  const [zoomLabel, setZoomLabel] = useState('1.0x');
  const [splitMode, setSplitMode] = useState<SplitMode>('block');
  const [splitProgress, setSplitProgress] = useState<{ percent: number; stage: string } | null>(null);
  const [trainEpochs, setTrainEpochs] = useState('35');
  const [trainOutWeights, setTrainOutWeights] = useState('models/eu_wheel_v3.pt');
  const [trainProgress, setTrainProgress] = useState<{ percent: number; stage: string; status: string } | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [loading, setLoading] = useState(true);
  const [loadingMsg, setLoadingMsg] = useState('Loading Studio...');

  // Mutable refs for 60fps canvas interaction & stable event handlers
  const datasetsRef = useRef(datasets);
  const activeDatasetRef = useRef(activeDataset);
  const activeSplitRef = useRef(activeSplit);
  const allImagesRef = useRef(allImages);
  const viewImagesRef = useRef<FrameItem[]>([]);
  const idxRef = useRef(idx);
  const boxesRef = useRef<Box[]>([]);
  const selectedIdxRef = useRef<number>(-1);
  const activeClassIdRef = useRef<number>(0);
  const drawOnlyRef = useRef<boolean>(false);
  const wheelOnlyRef = useRef<boolean>(false);
  const dirtyRef = useRef<boolean>(false);
  const undoStackRef = useRef<Box[][]>([]);
  const skippedStackRef = useRef<{ dataset: string; split: string; name: string }[]>([]);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const modeRef = useRef<'none' | 'draw' | 'move' | 'resize' | 'pan'>('none');
  const resizeHandleRef = useRef('');
  const startPtRef = useRef<{ x: number; y: number } | null>(null);
  const currPtRef = useRef<{ x: number; y: number } | null>(null);
  const hoverPtRef = useRef<{ x: number; y: number } | null>(null);
  const origBoxRef = useRef<Box | null>(null);
  const preDragSnapshotRef = useRef<Box[] | null>(null);

  const zoomRef = useRef(1.0);
  const panXRef = useRef(0);
  const panYRef = useRef(0);
  const panStartScreenRef = useRef<{ x: number; y: number } | null>(null);
  const panStartOffsetRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    datasetsRef.current = datasets;
  }, [datasets]);
  useEffect(() => {
    activeDatasetRef.current = activeDataset;
  }, [activeDataset]);
  useEffect(() => {
    activeSplitRef.current = activeSplit;
  }, [activeSplit]);
  useEffect(() => {
    allImagesRef.current = allImages;
  }, [allImages]);
  useEffect(() => {
    activeClassIdRef.current = activeClassId;
  }, [activeClassId]);
  useEffect(() => {
    drawOnlyRef.current = drawOnlyMode;
  }, [drawOnlyMode]);
  useEffect(() => {
    wheelOnlyRef.current = wheelOnlyMode;
  }, [wheelOnlyMode]);

  const viewImages = useMemo(() => {
    if (filterMode === 'prelabeled') return allImages.filter((x) => x.prelabeled);
    if (filterMode === 'unlabeled') return allImages.filter((x) => !x.labeled);
    if (filterMode === 'labeled') return allImages.filter((x) => x.labeled && !x.prelabeled);
    return allImages;
  }, [allImages, filterMode]);

  useEffect(() => {
    viewImagesRef.current = viewImages;
  }, [viewImages]);

  useEffect(() => {
    idxRef.current = idx;
  }, [idx]);

  const classColor = (cid: number) => PALETTE[Math.abs(cid || 0) % PALETTE.length];

  const className = useCallback((cid: number) => {
    const ds = datasetsRef.current[activeDatasetRef.current];
    const names = ds?.class_names || ['train_wheel'];
    return names[cid] !== undefined ? names[cid] : `cls_${cid}`;
  }, []);

  const isBoxVisible = useCallback(
    (b: Box) => {
      if (!wheelOnlyRef.current) return true;
      return className(b.class_id).toLowerCase() === 'train_wheel';
    },
    [className],
  );

  const cloneBoxes = (arr: Box[]) => arr.map((b) => ({ ...b }));

  const pushUndo = useCallback((snapshot?: Box[]) => {
    undoStackRef.current.push(snapshot || cloneBoxes(boxesRef.current));
    if (undoStackRef.current.length > 50) undoStackRef.current.shift();
  }, []);

  const markDirty = useCallback((val: boolean) => {
    dirtyRef.current = val;
    setDirty(val);
  }, []);

  const fitViewport = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width));
    canvas.height = Math.max(1, Math.round(rect.height));
  }, []);

  const getBaseFit = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !img.naturalWidth || !img.naturalHeight) {
      return { scale: 1, ox: 0, oy: 0 };
    }
    const baseScale = Math.min(canvas.width / img.naturalWidth, canvas.height / img.naturalHeight);
    const effScale = baseScale * zoomRef.current;
    const ox = (canvas.width - img.naturalWidth * effScale) / 2 + panXRef.current;
    const oy = (canvas.height - img.naturalHeight * effScale) / 2 + panYRef.current;
    return { scale: effScale, ox, oy };
  }, []);

  const getHandles = (b: Box) => {
    const mx = (b.x1 + b.x2) / 2;
    const my = (b.y1 + b.y2) / 2;
    return {
      nw: { x: b.x1, y: b.y1, cursor: 'nwse-resize' },
      n: { x: mx, y: b.y1, cursor: 'ns-resize' },
      ne: { x: b.x2, y: b.y1, cursor: 'nesw-resize' },
      e: { x: b.x2, y: my, cursor: 'ew-resize' },
      se: { x: b.x2, y: b.y2, cursor: 'nwse-resize' },
      s: { x: mx, y: b.y2, cursor: 'ns-resize' },
      sw: { x: b.x1, y: b.y2, cursor: 'nesw-resize' },
      w: { x: b.x1, y: my, cursor: 'ew-resize' },
    };
  };

  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    setBoxCount(boxesRef.current.length);
    if (!canvas || !canvas.width || !canvas.height || !img || !img.naturalWidth) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const { scale, ox, oy } = getBaseFit();
    ctx.save();
    ctx.translate(ox, oy);
    ctx.scale(scale, scale);

    ctx.drawImage(img, 0, 0);

    const sf = 1.0 / Math.max(0.05, scale);
    const lw = Math.max(1.5 * sf, 1);
    const hSize = Math.max(4.5 * sf, 2);
    const fontSize = Math.max(12 * sf, 6);
    ctx.font = `600 ${fontSize}px system-ui, sans-serif`;

    boxesRef.current.forEach((b, i) => {
      if (!isBoxVisible(b)) return;
      const col = classColor(b.class_id);
      const isSel = i === selectedIdxRef.current;
      ctx.lineWidth = isSel ? lw * 1.5 : lw;
      ctx.strokeStyle = isSel ? '#facc15' : col;
      ctx.fillStyle = isSel ? 'rgba(250, 204, 21, 0.16)' : 'rgba(34, 197, 94, 0.10)';
      ctx.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
      ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);

      const lbl = className(b.class_id);
      const tw = ctx.measureText(lbl).width + 8 * sf;
      const th = fontSize + 6 * sf;
      const ly = Math.max(0, b.y1 - th);
      ctx.fillStyle = isSel ? '#facc15' : col;
      ctx.fillRect(b.x1, ly, tw, th);
      ctx.fillStyle = '#0f172a';
      ctx.fillText(lbl, b.x1 + 4 * sf, ly + fontSize + 1 * sf);

      if (isSel) {
        const handles = getHandles(b);
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = Math.max(1 * sf, 0.5);
        for (const hp of Object.values(handles)) {
          ctx.fillRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
          ctx.strokeRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
        }
      }
    });

    if (modeRef.current === 'draw' && startPtRef.current && currPtRef.current) {
      const x1 = Math.min(startPtRef.current.x, currPtRef.current.x);
      const y1 = Math.min(startPtRef.current.y, currPtRef.current.y);
      const w = Math.abs(currPtRef.current.x - startPtRef.current.x);
      const h = Math.abs(currPtRef.current.y - startPtRef.current.y);
      ctx.lineWidth = lw;
      ctx.strokeStyle = '#facc15';
      ctx.strokeRect(x1, y1, w, h);
    }

    if (hoverPtRef.current && modeRef.current !== 'pan') {
      ctx.save();
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.45)';
      ctx.lineWidth = Math.max(1 * sf, 0.5);
      ctx.setLineDash([6 * sf, 4 * sf]);
      ctx.beginPath();
      ctx.moveTo(0, hoverPtRef.current.y);
      ctx.lineTo(img.naturalWidth, hoverPtRef.current.y);
      ctx.moveTo(hoverPtRef.current.x, 0);
      ctx.lineTo(hoverPtRef.current.x, img.naturalHeight);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [className, getBaseFit, isBoxVisible]);

  const resetZoom = useCallback(() => {
    zoomRef.current = 1.0;
    panXRef.current = 0;
    panYRef.current = 0;
    setZoomLabel('1.0x');
    redraw();
  }, [redraw]);

  const loadFrameItem = useCallback(
    async (dsName: string, splitName: string, item: FrameItem | undefined) => {
      if (!item) {
        boxesRef.current = [];
        selectedIdxRef.current = -1;
        setBoxCount(0);
        const canvas = canvasRef.current;
        if (canvas) {
          const ctx = canvas.getContext('2d');
          ctx?.clearRect(0, 0, canvas.width, canvas.height);
        }
        setLoading(false);
        return;
      }
      setLoading(true);
      setLoadingMsg(`Loading ${item.name}...`);
      try {
        const url = `/api/labels?dataset=${encodeURIComponent(dsName)}&split=${encodeURIComponent(
          splitName,
        )}&name=${encodeURIComponent(item.name)}`;
        const res = await fetch(url);
        const data = await res.json();
        boxesRef.current = data.boxes || [];
        undoStackRef.current = [];
        selectedIdxRef.current = boxesRef.current.findIndex((b) => isBoxVisible(b));
        markDirty(false);
        setBoxCount(boxesRef.current.length);

        const img = new Image();
        img.onload = () => {
          imgRef.current = img;
          fitViewport();
          zoomRef.current = 1.0;
          panXRef.current = 0;
          panYRef.current = 0;
          setZoomLabel('1.0x');
          redraw();
          setLoading(false);
        };
        img.onerror = () => {
          setLoading(false);
          onToast(`Failed to load ${item.name}`, '#b91c1c');
        };
        img.src = `/image?dataset=${encodeURIComponent(dsName)}&split=${encodeURIComponent(
          splitName,
        )}&name=${encodeURIComponent(item.name)}&t=${Date.now()}`;
      } catch {
        setLoading(false);
        onToast(`Failed to load labels for ${item.name}`, '#b91c1c');
      }
    },
    [fitViewport, isBoxVisible, markDirty, onToast, redraw],
  );

  const loadSplitImages = useCallback(
    async (
      dsName: string,
      splitName: string,
      fMode: FilterMode,
      jumpToFirstUnlabeled = false,
      selectName: string | null = null,
    ) => {
      setLoading(true);
      setLoadingMsg(`Loading ${dsName}/${splitName}...`);
      try {
        const url = `/api/list?dataset=${encodeURIComponent(dsName)}&split=${encodeURIComponent(splitName)}`;
        const res = await fetch(url);
        const data = await res.json();
        const imgs: FrameItem[] = data.images || [];
        allImagesRef.current = imgs;
        setAllImages(imgs);

        const filtered =
          fMode === 'prelabeled'
            ? imgs.filter((x) => x.prelabeled)
            : fMode === 'unlabeled'
              ? imgs.filter((x) => !x.labeled)
              : fMode === 'labeled'
                ? imgs.filter((x) => x.labeled && !x.prelabeled)
                : imgs;
        viewImagesRef.current = filtered;

        let nextIdx = 0;
        if (selectName) {
          const found = filtered.findIndex((x) => x.name === selectName);
          nextIdx = found >= 0 ? found : Math.min(Math.max(0, idxRef.current), Math.max(0, filtered.length - 1));
        } else if (jumpToFirstUnlabeled && fMode === 'all') {
          const firstNew = filtered.findIndex((x) => !x.labeled);
          nextIdx = firstNew >= 0 ? firstNew : 0;
        } else {
          nextIdx = Math.min(idxRef.current, Math.max(0, filtered.length - 1));
        }
        idxRef.current = nextIdx;
        setIdx(nextIdx);
        await loadFrameItem(dsName, splitName, filtered[nextIdx]);
      } catch {
        setLoading(false);
        onToast('Failed to list dataset frames', '#b91c1c');
      }
    },
    [loadFrameItem, onToast],
  );

  useEffect(() => {
    document.title = 'Axle Counter Studio — Labeler';
    void (async () => {
      setLoading(true);
      setLoadingMsg('Loading datasets...');
      try {
        const res = await fetch('/api/datasets');
        const data = await res.json();
        const dsMap: Record<string, DatasetInfo> = data.datasets || {};
        datasetsRef.current = dsMap;
        setDatasets(dsMap);

        const initDs = data.initial_dataset || Object.keys(dsMap)[0] || '';
        activeDatasetRef.current = initDs;
        setActiveDataset(initDs);

        const dsInfo = dsMap[initDs];
        const initSplit = dsInfo ? (dsInfo.splits.includes('raw') ? 'raw' : dsInfo.splits[0] || '') : '';
        activeSplitRef.current = initSplit;
        setActiveSplit(initSplit);

        if (initDs && initSplit) {
          await loadSplitImages(initDs, initSplit, 'all', true);
        } else {
          setLoading(false);
        }
      } catch {
        setLoading(false);
        onToast('Failed to initialize Studio', '#b91c1c');
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const onResize = () => {
      fitViewport();
      redraw();
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [fitViewport, redraw]);

  // Refit canvas when sidebar is toggled
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      fitViewport();
      redraw();
    });
    return () => window.cancelAnimationFrame(id);
  }, [sidebarOpen, fitViewport, redraw]);

  const saveCurrent = useCallback(
    async (showToast = false) => {
      const item = viewImagesRef.current[idxRef.current];
      const img = imgRef.current;
      if (!item || !img || !img.naturalWidth || !img.naturalHeight) return;
      await fetch('/api/labels', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: activeDatasetRef.current,
          split: activeSplitRef.current,
          name: item.name,
          width: img.naturalWidth,
          height: img.naturalHeight,
          boxes: boxesRef.current,
        }),
      });
      const newCount = boxesRef.current.length;
      setAllImages((prev) =>
        prev.map((x) =>
          x.name === item.name ? { ...x, labeled: true, prelabeled: false, box_count: newCount } : x,
        ),
      );
      markDirty(false);
      if (showToast) onToast(`Saved ${newCount} box(es) for ${item.name}`);
    },
    [markDirty, onToast],
  );

  const nextImg = useCallback(async () => {
    await saveCurrent(false);
    if (idxRef.current + 1 < viewImagesRef.current.length) {
      const n = idxRef.current + 1;
      idxRef.current = n;
      setIdx(n);
      await loadFrameItem(activeDatasetRef.current, activeSplitRef.current, viewImagesRef.current[n]);
    } else {
      onToast('Last image saved!');
    }
  }, [loadFrameItem, onToast, saveCurrent]);

  const prevImg = useCallback(async () => {
    await saveCurrent(false);
    if (idxRef.current > 0) {
      const n = idxRef.current - 1;
      idxRef.current = n;
      setIdx(n);
      await loadFrameItem(activeDatasetRef.current, activeSplitRef.current, viewImagesRef.current[n]);
    }
  }, [loadFrameItem, saveCurrent]);

  const undoSkip = useCallback(async () => {
    const last = skippedStackRef.current.length
      ? skippedStackRef.current.pop()!
      : { dataset: activeDatasetRef.current, split: activeSplitRef.current, name: '' };
    const res = await fetch('/api/unskip', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(last),
    });
    const data = await res.json();
    if (!data.ok) {
      onToast(data.error || 'No skipped frame to restore', '#475569');
      return;
    }
    const restoredName = data.name || last.name;
    if (last.dataset === activeDatasetRef.current && last.split === activeSplitRef.current) {
      await loadSplitImages(activeDatasetRef.current, activeSplitRef.current, filterMode, false, restoredName);
    }
    onToast(`Restored ${restoredName}`);
  }, [filterMode, loadSplitImages, onToast]);

  const undoAction = useCallback(() => {
    if (!undoStackRef.current.length) {
      if (skippedStackRef.current.length) {
        void undoSkip();
        return;
      }
      onToast('Nothing to undo', '#475569');
      return;
    }
    boxesRef.current = undoStackRef.current.pop()!;
    if (selectedIdxRef.current >= boxesRef.current.length) {
      selectedIdxRef.current = boxesRef.current.length - 1;
    }
    if (selectedIdxRef.current >= 0 && !isBoxVisible(boxesRef.current[selectedIdxRef.current])) {
      selectedIdxRef.current = -1;
    }
    markDirty(true);
    redraw();
  }, [isBoxVisible, markDirty, onToast, redraw, undoSkip]);

  const deleteSelected = useCallback(() => {
    const visibleIndices = boxesRef.current
      .map((b, i) => (isBoxVisible(b) ? i : -1))
      .filter((i) => i >= 0);
    if (!visibleIndices.length) return;
    const target =
      selectedIdxRef.current >= 0 && isBoxVisible(boxesRef.current[selectedIdxRef.current])
        ? selectedIdxRef.current
        : visibleIndices[visibleIndices.length - 1];
    pushUndo();
    boxesRef.current.splice(target, 1);
    selectedIdxRef.current = -1;
    markDirty(true);
    redraw();
  }, [isBoxVisible, markDirty, pushUndo, redraw]);

  const clearBoxes = useCallback(() => {
    const remaining = wheelOnlyRef.current ? boxesRef.current.filter((b) => !isBoxVisible(b)) : [];
    if (remaining.length === boxesRef.current.length) return;
    pushUndo();
    boxesRef.current = remaining;
    selectedIdxRef.current = -1;
    markDirty(true);
    redraw();
  }, [isBoxVisible, markDirty, pushUndo, redraw]);

  const skipImg = useCallback(async () => {
    const item = viewImagesRef.current[idxRef.current];
    if (!item) return;
    const res = await fetch('/api/skip', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset: activeDatasetRef.current,
        split: activeSplitRef.current,
        name: item.name,
      }),
    });
    const data = await res.json();
    if (data.ok) {
      skippedStackRef.current.push({
        dataset: activeDatasetRef.current,
        split: activeSplitRef.current,
        name: item.name,
      });
      const updated = allImagesRef.current.filter((x) => x.name !== item.name);
      allImagesRef.current = updated;
      setAllImages(updated);

      const nextFiltered =
        filterMode === 'prelabeled'
          ? updated.filter((x) => x.prelabeled)
          : filterMode === 'unlabeled'
            ? updated.filter((x) => !x.labeled)
            : filterMode === 'labeled'
              ? updated.filter((x) => x.labeled && !x.prelabeled)
              : updated;
      viewImagesRef.current = nextFiltered;
      const nextIdx = Math.min(idxRef.current, Math.max(0, nextFiltered.length - 1));
      idxRef.current = nextIdx;
      setIdx(nextIdx);
      await loadFrameItem(activeDatasetRef.current, activeSplitRef.current, nextFiltered[nextIdx]);
      onToast(`Skipped ${item.name} (press U to undo)`, '#b45309');
    }
  }, [filterMode, loadFrameItem, onToast]);

  const toggleWheelOnly = useCallback(() => {
    setWheelOnlyMode((prev) => {
      const next = !prev;
      wheelOnlyRef.current = next;
      if (next) {
        const ds = datasetsRef.current[activeDatasetRef.current];
        if (ds) {
          const twIdx = ds.class_names.findIndex((n) => n.toLowerCase() === 'train_wheel');
          if (twIdx >= 0) {
            activeClassIdRef.current = twIdx;
            setActiveClassId(twIdx);
          }
        }
        if (
          selectedIdxRef.current >= 0 &&
          boxesRef.current[selectedIdxRef.current] &&
          !isBoxVisible(boxesRef.current[selectedIdxRef.current])
        ) {
          selectedIdxRef.current = -1;
        }
      }
      redraw();
      return next;
    });
  }, [isBoxVisible, redraw]);

  const buildSplit = useCallback(async () => {
    await saveCurrent(false);
    setSplitProgress({ percent: 0, stage: `Starting ${splitMode} split...` });
    try {
      const startRes = await fetch('/api/split/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset: activeDatasetRef.current, split_mode: splitMode }),
      });
      const startData = await startRes.json();
      if (!startData.ok || !startData.job_id) {
        onToast(startData.error || 'Error starting split', '#b91c1c');
        return;
      }
      const jobId: string = startData.job_id;
      while (true) {
        const stRes = await fetch(`/api/split/status?job_id=${encodeURIComponent(jobId)}`);
        const st = await stRes.json();
        setSplitProgress({ percent: Number(st.percent || 0), stage: st.stage || 'Building split...' });
        if (st.status === 'done') {
          onToast(`Split (${splitMode}) built: ${st.train} train / ${st.valid} valid -> data.yaml`);
          const dsRes = await fetch('/api/datasets');
          const dsData = await dsRes.json();
          if (dsData.datasets) {
            datasetsRef.current = dsData.datasets;
            setDatasets(dsData.datasets);
          }
          break;
        }
        if (st.status === 'error' || !st.ok) {
          onToast(st.error || 'Error building split', '#b91c1c');
          break;
        }
        await new Promise((r) => window.setTimeout(r, 120));
      }
    } finally {
      window.setTimeout(() => setSplitProgress(null), 600);
    }
  }, [onToast, saveCurrent, splitMode]);

  const pollTrainJob = useCallback(
    async (jobId: string) => {
      while (true) {
        const stRes = await fetch(`/api/train/status?job_id=${encodeURIComponent(jobId)}`);
        const st = await stRes.json();
        setTrainProgress({
          percent: Number(st.percent || 0),
          stage: st.stage || 'Training...',
          status: st.status || 'running',
        });
        if (st.status === 'done') {
          onToast(`Training complete! Saved ${st.out_weights}`);
          break;
        }
        if (st.status === 'error' || !st.ok) {
          onToast(st.error || 'Training failed', '#b91c1c');
          break;
        }
        await new Promise((r) => window.setTimeout(r, 1000));
      }
    },
    [onToast],
  );

  const startTraining = useCallback(async () => {
    await saveCurrent(false);
    const epochsNum = Math.max(1, Math.min(300, parseInt(trainEpochs, 10) || 35));
    setTrainProgress({ percent: 0, stage: 'Starting YOLO training...', status: 'running' });
    try {
      const res = await fetch('/api/train/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: activeDatasetRef.current,
          epochs: epochsNum,
          out_weights: trainOutWeights.trim() || 'models/eu_wheel_v3.pt',
        }),
      });
      const data = await res.json();
      if (!data.ok || !data.job_id) {
        setTrainProgress(null);
        onToast(data.error || 'Unable to start training', '#b91c1c');
        return;
      }
      await pollTrainJob(data.job_id);
    } catch (e) {
      setTrainProgress(null);
      onToast(String(e), '#b91c1c');
    }
  }, [onToast, pollTrainJob, saveCurrent, trainEpochs, trainOutWeights]);

  // Reconnect to an already-running training job if the page was refreshed
  useEffect(() => {
    void fetch('/api/train/status')
      .then((r) => r.json())
      .then((st) => {
        if (st.status === 'running' && st.job_id) {
          void pollTrainJob(st.job_id);
        }
      })
      .catch(() => {});
  }, [pollTrainJob]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'SELECT' || tag === 'INPUT') return;
      if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {
        e.preventDefault();
        undoAction();
      } else if (e.code === 'Space' || e.key === 'Enter' || e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') {
        e.preventDefault();
        void nextImg();
      } else if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') {
        e.preventDefault();
        void prevImg();
      } else if (e.key === 'z' || e.key === 'Z') {
        e.preventDefault();
        undoAction();
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        deleteSelected();
      } else if (e.key === 'h' || e.key === 'H') {
        toggleWheelOnly();
      } else if (e.key === 'c' || e.key === 'C') {
        clearBoxes();
      } else if (e.key === 'e' || e.key === 'E') {
        setDrawOnlyMode((v) => !v);
      } else if (e.key === 'u' || e.key === 'U') {
        void undoSkip();
      } else if (e.key === '0') {
        resetZoom();
      } else if (e.key === 's' || e.key === 'S') {
        void skipImg();
      } else if (e.key >= '1' && e.key <= '9') {
        const cid = parseInt(e.key, 10) - 1;
        const ds = datasetsRef.current[activeDatasetRef.current];
        if (ds && cid < ds.class_names.length) {
          activeClassIdRef.current = cid;
          setActiveClassId(cid);
          if (
            selectedIdxRef.current >= 0 &&
            selectedIdxRef.current < boxesRef.current.length &&
            isBoxVisible(boxesRef.current[selectedIdxRef.current])
          ) {
            pushUndo();
            boxesRef.current[selectedIdxRef.current].class_id = cid;
            markDirty(true);
            redraw();
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    clearBoxes,
    deleteSelected,
    isBoxVisible,
    markDirty,
    nextImg,
    prevImg,
    pushUndo,
    redraw,
    resetZoom,
    skipImg,
    toggleWheelOnly,
    undoAction,
    undoSkip,
  ]);

  // Global mouseup for finishing draw/move/resize/pan
  useEffect(() => {
    const onMouseUp = (e: MouseEvent) => {
      if (modeRef.current === 'pan') {
        modeRef.current = 'none';
        panStartScreenRef.current = null;
        panStartOffsetRef.current = null;
        if (canvasRef.current) canvasRef.current.style.cursor = 'crosshair';
        return;
      }
      if (e.button !== 0 || modeRef.current === 'none') return;
      if (modeRef.current === 'draw' && startPtRef.current && currPtRef.current) {
        const x1 = Math.min(startPtRef.current.x, currPtRef.current.x);
        const y1 = Math.min(startPtRef.current.y, currPtRef.current.y);
        const x2 = Math.max(startPtRef.current.x, currPtRef.current.x);
        const y2 = Math.max(startPtRef.current.y, currPtRef.current.y);
        if (x2 - x1 >= 6 && y2 - y1 >= 6) {
          pushUndo();
          boxesRef.current.push({ x1, y1, x2, y2, class_id: activeClassIdRef.current });
          selectedIdxRef.current = boxesRef.current.length - 1;
          markDirty(true);
        }
      } else if (modeRef.current === 'resize' && selectedIdxRef.current >= 0) {
        const b = boxesRef.current[selectedIdxRef.current];
        const x1 = Math.min(b.x1, b.x2);
        const x2 = Math.max(b.x1, b.x2);
        const y1 = Math.min(b.y1, b.y2);
        const y2 = Math.max(b.y1, b.y2);
        boxesRef.current[selectedIdxRef.current] = {
          x1,
          y1,
          x2: Math.max(x1 + 4, x2),
          y2: Math.max(y1 + 4, y2),
          class_id: b.class_id,
        };
        const ob = origBoxRef.current;
        const nb = boxesRef.current[selectedIdxRef.current];
        if (
          preDragSnapshotRef.current &&
          ob &&
          (ob.x1 !== nb.x1 || ob.y1 !== nb.y1 || ob.x2 !== nb.x2 || ob.y2 !== nb.y2)
        ) {
          pushUndo(preDragSnapshotRef.current);
        }
      } else if (modeRef.current === 'move' && selectedIdxRef.current >= 0 && preDragSnapshotRef.current && origBoxRef.current) {
        const b = boxesRef.current[selectedIdxRef.current];
        if (origBoxRef.current.x1 !== b.x1 || origBoxRef.current.y1 !== b.y1) {
          pushUndo(preDragSnapshotRef.current);
        }
      }
      modeRef.current = 'none';
      resizeHandleRef.current = '';
      origBoxRef.current = null;
      preDragSnapshotRef.current = null;
      redraw();
    };
    window.addEventListener('mouseup', onMouseUp);
    return () => window.removeEventListener('mouseup', onMouseUp);
  }, [markDirty, pushUndo, redraw]);

  // Wheel zoom listener (needs passive: false)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      const img = imgRef.current;
      if (!img || !img.naturalWidth) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const before = getBaseFit();
      const imgX = (mx - before.ox) / before.scale;
      const imgY = (my - before.oy) / before.scale;

      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      zoomRef.current = Math.max(1.0, Math.min(6.0, zoomRef.current * factor));
      if (zoomRef.current <= 1.01) {
        zoomRef.current = 1.0;
        panXRef.current = 0;
        panYRef.current = 0;
      } else {
        const baseScale = Math.min(canvas.width / img.naturalWidth, canvas.height / img.naturalHeight);
        const newScale = baseScale * zoomRef.current;
        const centeredOx = (canvas.width - img.naturalWidth * newScale) / 2;
        const centeredOy = (canvas.height - img.naturalHeight * newScale) / 2;
        panXRef.current = mx - imgX * newScale - centeredOx;
        panYRef.current = my - imgY * newScale - centeredOy;
      }
      setZoomLabel(`${zoomRef.current.toFixed(1)}x`);
      redraw();
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, [getBaseFit, redraw]);

  const toImgCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const { scale, ox, oy } = getBaseFit();
    const ix = (sx - ox) / Math.max(0.05, scale);
    const iy = (sy - oy) / Math.max(0.05, scale);
    return {
      x: Math.max(0, Math.min(img.naturalWidth || 0, Math.round(ix))),
      y: Math.max(0, Math.min(img.naturalHeight || 0, Math.round(iy))),
    };
  };

  const hitTest = (pt: { x: number; y: number }) => {
    const { scale } = getBaseFit();
    const sf = scale > 0 ? 1.0 / scale : 1.0;
    const tol = Math.max(8, Math.round(10 * sf));
    const order: number[] = [];
    if (
      selectedIdxRef.current >= 0 &&
      selectedIdxRef.current < boxesRef.current.length &&
      isBoxVisible(boxesRef.current[selectedIdxRef.current])
    ) {
      order.push(selectedIdxRef.current);
    }
    for (let i = boxesRef.current.length - 1; i >= 0; i--) {
      if (i !== selectedIdxRef.current && isBoxVisible(boxesRef.current[i])) order.push(i);
    }
    for (const bi of order) {
      const handles = getHandles(boxesRef.current[bi]);
      for (const [hname, hp] of Object.entries(handles)) {
        if (Math.abs(pt.x - hp.x) <= tol && Math.abs(pt.y - hp.y) <= tol) {
          return { type: 'handle' as const, boxIdx: bi, handle: hname, cursor: hp.cursor };
        }
      }
    }
    for (const bi of order) {
      const b = boxesRef.current[bi];
      if (pt.x >= b.x1 && pt.x <= b.x2 && pt.y >= b.y1 && pt.y <= b.y2) {
        return { type: 'box' as const, boxIdx: bi, handle: '', cursor: 'move' };
      }
    }
    return { type: 'empty' as const, boxIdx: -1, handle: '', cursor: 'crosshair' };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!viewImagesRef.current[idxRef.current]) return;
    if (e.button === 1 || (e.button === 0 && e.altKey)) {
      e.preventDefault();
      modeRef.current = 'pan';
      panStartScreenRef.current = { x: e.clientX, y: e.clientY };
      panStartOffsetRef.current = { x: panXRef.current, y: panYRef.current };
      if (canvasRef.current) canvasRef.current.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;
    const pt = toImgCoords(e);
    startPtRef.current = pt;
    currPtRef.current = pt;

    if (drawOnlyRef.current || e.shiftKey) {
      selectedIdxRef.current = -1;
      modeRef.current = 'draw';
      redraw();
      return;
    }

    const hit = hitTest(pt);
    if (hit.type === 'handle') {
      selectedIdxRef.current = hit.boxIdx;
      modeRef.current = 'resize';
      resizeHandleRef.current = hit.handle;
      origBoxRef.current = { ...boxesRef.current[hit.boxIdx] };
      preDragSnapshotRef.current = cloneBoxes(boxesRef.current);
      setActiveClassId(origBoxRef.current.class_id);
    } else if (hit.type === 'box') {
      selectedIdxRef.current = hit.boxIdx;
      modeRef.current = 'move';
      origBoxRef.current = { ...boxesRef.current[hit.boxIdx] };
      preDragSnapshotRef.current = cloneBoxes(boxesRef.current);
      setActiveClassId(origBoxRef.current.class_id);
    } else {
      selectedIdxRef.current = -1;
      modeRef.current = 'draw';
    }
    redraw();
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!viewImagesRef.current[idxRef.current]) return;
    if (modeRef.current === 'pan' && panStartScreenRef.current && panStartOffsetRef.current) {
      panXRef.current = panStartOffsetRef.current.x + (e.clientX - panStartScreenRef.current.x);
      panYRef.current = panStartOffsetRef.current.y + (e.clientY - panStartScreenRef.current.y);
      redraw();
      return;
    }
    const pt = toImgCoords(e);
    hoverPtRef.current = pt;
    if (modeRef.current === 'none') {
      if (canvasRef.current) {
        canvasRef.current.style.cursor = drawOnlyRef.current || e.shiftKey ? 'crosshair' : hitTest(pt).cursor;
      }
      redraw();
      return;
    }
    currPtRef.current = pt;
    const img = imgRef.current;
    if (modeRef.current === 'resize' && selectedIdxRef.current >= 0 && origBoxRef.current) {
      const b = { ...origBoxRef.current };
      const h = resizeHandleRef.current;
      if (h.includes('w')) b.x1 = pt.x;
      if (h.includes('e')) b.x2 = pt.x;
      if (h.includes('n')) b.y1 = pt.y;
      if (h.includes('s')) b.y2 = pt.y;
      boxesRef.current[selectedIdxRef.current] = b;
      markDirty(true);
    } else if (modeRef.current === 'move' && selectedIdxRef.current >= 0 && origBoxRef.current && startPtRef.current && img) {
      const dx = pt.x - startPtRef.current.x;
      const dy = pt.y - startPtRef.current.y;
      const bw = origBoxRef.current.x2 - origBoxRef.current.x1;
      const bh = origBoxRef.current.y2 - origBoxRef.current.y1;
      const nx1 = Math.max(0, Math.min(img.naturalWidth - bw, origBoxRef.current.x1 + dx));
      const ny1 = Math.max(0, Math.min(img.naturalHeight - bh, origBoxRef.current.y1 + dy));
      boxesRef.current[selectedIdxRef.current] = {
        x1: nx1,
        y1: ny1,
        x2: nx1 + bw,
        y2: ny1 + bh,
        class_id: origBoxRef.current.class_id,
      };
      if (dx !== 0 || dy !== 0) markDirty(true);
    }
    redraw();
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (!viewImagesRef.current[idxRef.current]) return;
    const pt = toImgCoords(e);
    for (let i = boxesRef.current.length - 1; i >= 0; i--) {
      const b = boxesRef.current[i];
      if (!isBoxVisible(b)) continue;
      if (pt.x >= b.x1 && pt.x <= b.x2 && pt.y >= b.y1 && pt.y <= b.y2) {
        pushUndo();
        boxesRef.current.splice(i, 1);
        if (selectedIdxRef.current === i) selectedIdxRef.current = -1;
        else if (selectedIdxRef.current > i) selectedIdxRef.current--;
        markDirty(true);
        redraw();
        return;
      }
    }
  };

  const currentDs = datasets[activeDataset];
  const preCount = allImages.filter((x) => x.prelabeled).length;
  const reviewedCount = allImages.filter((x) => x.labeled && !x.prelabeled).length;
  const newCount = allImages.filter((x) => !x.labeled).length;
  const total = Math.max(1, allImages.length);
  const currentItem = viewImages[idx];

  return (
    <div className="studio-shell">
      <AppBar
        activeRoute="/"
        onNavigate={onNavigate}
        onOpenShortcuts={onOpenShortcuts}
        rightSlot={
          <>
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              title="Toggle sidebar (handy on smaller laptop screens)"
            >
              {sidebarOpen ? 'Hide Panel' : 'Show Panel'}
            </button>
            <span className="stat-pill" aria-live="polite">
              {viewImages.length ? `${idx + 1} / ${viewImages.length}` : '0 / 0'} | Reviewed: {reviewedCount}/
              {allImages.length} | Boxes: {boxCount}
            </span>
            <button type="button" className={dirty ? 'dirty' : ''} onClick={() => void saveCurrent(true)}>
              {dirty ? 'Save *' : 'Save'}
            </button>
            <button type="button" className="primary" onClick={() => void nextImg()}>
              Save &amp; Next (Space) →
            </button>
          </>
        }
      />

      <div className="progress-bar" title="Green: Reviewed | Amber: Pre-labeled | Grey: Unlabeled">
        <div className="pb-reviewed" style={{ width: `${((100 * reviewedCount) / total).toFixed(1)}%` }} />
        <div className="pb-pre" style={{ width: `${((100 * preCount) / total).toFixed(1)}%` }} />
      </div>

      <div className="workspace">
        <aside className={`sidebar${sidebarOpen ? '' : ' collapsed'}`}>
          <div className="section">
            <div className="sec-title">Dataset &amp; Navigation</div>
            <div className="field">
              <label htmlFor="dsSelect">Dataset</label>
              <select
                id="dsSelect"
                value={activeDataset}
                onChange={async (e) => {
                  if (dirtyRef.current) await saveCurrent(false);
                  const nextDs = e.target.value;
                  activeDatasetRef.current = nextDs;
                  setActiveDataset(nextDs);
                  const dsInfo = datasetsRef.current[nextDs];
                  const nextSplit = dsInfo ? (dsInfo.splits.includes('raw') ? 'raw' : dsInfo.splits[0] || '') : '';
                  activeSplitRef.current = nextSplit;
                  setActiveSplit(nextSplit);
                  setActiveClassId(0);
                  if (nextSplit) await loadSplitImages(nextDs, nextSplit, filterMode, true);
                }}
              >
                {Object.keys(datasets).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </div>
            <div className="btn-row">
              <div className="field">
                <label htmlFor="splitSelect">Split</label>
                <select
                  id="splitSelect"
                  value={activeSplit}
                  onChange={async (e) => {
                    if (dirtyRef.current) await saveCurrent(false);
                    const nextSplit = e.target.value;
                    activeSplitRef.current = nextSplit;
                    setActiveSplit(nextSplit);
                    await loadSplitImages(activeDatasetRef.current, nextSplit, filterMode, true);
                  }}
                >
                  {(currentDs?.splits || []).map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="filterSelect">Show</label>
                <select
                  id="filterSelect"
                  value={filterMode}
                  onChange={async (e) => {
                    if (dirtyRef.current) await saveCurrent(false);
                    const nextF = e.target.value as FilterMode;
                    setFilterMode(nextF);
                    const filtered =
                      nextF === 'prelabeled'
                        ? allImagesRef.current.filter((x) => x.prelabeled)
                        : nextF === 'unlabeled'
                          ? allImagesRef.current.filter((x) => !x.labeled)
                          : nextF === 'labeled'
                            ? allImagesRef.current.filter((x) => x.labeled && !x.prelabeled)
                            : allImagesRef.current;
                    viewImagesRef.current = filtered;
                    const nextIdx = 0;
                    idxRef.current = nextIdx;
                    setIdx(nextIdx);
                    await loadFrameItem(activeDatasetRef.current, activeSplitRef.current, filtered[nextIdx]);
                  }}
                >
                  <option value="all">All ({allImages.length})</option>
                  <option value="prelabeled">Pre-labeled ({preCount})</option>
                  <option value="unlabeled">New ({newCount})</option>
                  <option value="labeled">Labeled ({reviewedCount})</option>
                </select>
              </div>
            </div>
            <div className="field">
              <label htmlFor="frameSelect">Frame</label>
              <select
                id="frameSelect"
                value={String(idx)}
                onChange={async (e) => {
                  if (dirtyRef.current) await saveCurrent(false);
                  const n = parseInt(e.target.value, 10) || 0;
                  idxRef.current = n;
                  setIdx(n);
                  await loadFrameItem(activeDatasetRef.current, activeSplitRef.current, viewImagesRef.current[n]);
                }}
              >
                {viewImages.map((item, i) => {
                  const badge = item.prelabeled
                    ? `[auto ${item.box_count}] `
                    : item.labeled
                      ? `[${item.box_count}] `
                      : '[new] ';
                  return (
                    <option key={item.name} value={String(i)}>
                      {i + 1}. {badge}
                      {item.name}
                    </option>
                  );
                })}
              </select>
            </div>
            <div className="btn-row">
              <button type="button" onClick={() => void prevImg()}>
                ← Prev (A)
              </button>
              <button type="button" onClick={() => void nextImg()}>
                Next (D) →
              </button>
            </div>
          </div>

          <div className="section">
            <div className="sec-title">Annotation Tools</div>
            <div className="field">
              <label htmlFor="classSelect">Active Class (1–9)</label>
              <select
                id="classSelect"
                value={String(activeClassId)}
                onChange={(e) => {
                  const cid = parseInt(e.target.value, 10) || 0;
                  activeClassIdRef.current = cid;
                  setActiveClassId(cid);
                  if (
                    selectedIdxRef.current >= 0 &&
                    selectedIdxRef.current < boxesRef.current.length &&
                    isBoxVisible(boxesRef.current[selectedIdxRef.current])
                  ) {
                    pushUndo();
                    boxesRef.current[selectedIdxRef.current].class_id = cid;
                    markDirty(true);
                    redraw();
                  }
                }}
              >
                {(currentDs?.class_names || ['train_wheel']).map((cname, i) => (
                  <option key={cname} value={String(i)}>
                    {i}: {cname}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              className={`full${drawOnlyMode ? ' primary' : ''}`}
              onClick={() => setDrawOnlyMode((v) => !v)}
            >
              {drawOnlyMode ? 'Mode: Draw/Superpose (E)' : 'Mode: Edit (E)'}
            </button>
            <button
              type="button"
              className={`full${wheelOnlyMode ? ' primary' : ''}`}
              onClick={toggleWheelOnly}
            >
              {wheelOnlyMode ? 'Only train_wheel: ON (H)' : 'Only train_wheel (H)'}
            </button>
            <div className="btn-row-3">
              <button type="button" onClick={undoAction} title="Ctrl+Z">
                Undo
              </button>
              <button type="button" onClick={deleteSelected} title="Del">
                Del Box
              </button>
              <button type="button" onClick={clearBoxes} title="C">
                Clear
              </button>
            </div>
          </div>

          <div className="section">
            <div className="sec-title">Frame &amp; Viewport</div>
            <div className="btn-row">
              <button type="button" className="danger" onClick={() => void skipImg()}>
                Skip (S)
              </button>
              <button type="button" onClick={() => void undoSkip()}>
                Undo Skip (U)
              </button>
            </div>
            <button type="button" className="full" onClick={resetZoom}>
              Zoom: {zoomLabel} (Reset 0)
            </button>
          </div>

          {activeSplit === 'raw' && (
            <div className="section">
              <div className="sec-title">Build Training Split</div>
              <div className="field">
                <label htmlFor="splitModeSelect">Split Strategy</label>
                <select
                  id="splitModeSelect"
                  value={splitMode}
                  onChange={(e) => setSplitMode(e.target.value as SplitMode)}
                >
                  <option value="block">block (per-video timeline)</option>
                  <option value="random">random (shuffle)</option>
                  <option value="group">group (whole videos)</option>
                </select>
              </div>
              <button
                type="button"
                className="success full"
                disabled={splitProgress !== null}
                onClick={() => void buildSplit()}
              >
                {splitProgress ? `Building... ${splitProgress.percent.toFixed(0)}%` : 'Build Train/Val Split'}
              </button>
              {splitProgress && (
                <div className="split-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(splitProgress.percent)}>
                  <div className="split-progress-track">
                    <div className="split-progress-fill" style={{ width: `${splitProgress.percent}%` }} />
                  </div>
                  <div className="split-progress-label">{splitProgress.stage}</div>
                </div>
              )}
            </div>
          )}

          {activeSplit === 'raw' && (
            <div className="section">
              <div className="sec-title">Train YOLO Model</div>
              <div className="btn-row">
                <div className="field">
                  <label htmlFor="trainEpochs">Epochs</label>
                  <input
                    id="trainEpochs"
                    type="number"
                    min={1}
                    max={300}
                    value={trainEpochs}
                    onChange={(e) => setTrainEpochs(e.target.value)}
                    style={{ width: '100%' }}
                  />
                </div>
                <div className="field">
                  <label htmlFor="trainWeights">Output .pt</label>
                  <input
                    id="trainWeights"
                    type="text"
                    value={trainOutWeights}
                    onChange={(e) => setTrainOutWeights(e.target.value)}
                    style={{ width: '100%' }}
                  />
                </div>
              </div>
              <button
                type="button"
                className="primary full"
                disabled={trainProgress?.status === 'running'}
                onClick={() => void startTraining()}
              >
                {trainProgress?.status === 'running'
                  ? `Training... ${trainProgress.percent.toFixed(0)}%`
                  : 'Train Model (GPU/CPU)'}
              </button>
              {trainProgress && (
                <div
                  className="split-progress"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(trainProgress.percent)}
                >
                  <div className="split-progress-track">
                    <div className="split-progress-fill" style={{ width: `${trainProgress.percent}%` }} />
                  </div>
                  <div className="split-progress-label" title={trainProgress.stage}>
                    {trainProgress.stage}
                  </div>
                </div>
              )}
            </div>
          )}
        </aside>

        <main className="stage">
          <div className="canvas-wrap">
            <canvas
              ref={canvasRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseLeave={() => {
                hoverPtRef.current = null;
                redraw();
              }}
              onContextMenu={handleContextMenu}
            />
            <LoadingOverlay visible={loading} message={loadingMsg} />
          </div>
          <footer className="studio-footer">
            <div>
              <b>Wheel:</b> Zoom &nbsp;|&nbsp; <b>Shift+Drag:</b> Superpose &nbsp;|&nbsp; Press <kbd>?</kbd> for all
              shortcuts
            </div>
            <div>{currentItem ? `${activeDataset}/${activeSplit}/${currentItem.name}` : ''}</div>
          </footer>
        </main>
      </div>
    </div>
  );
}
