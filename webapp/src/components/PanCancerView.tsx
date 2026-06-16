import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as d3 from 'd3';
import {
  loadPanCancerData,
  selectTopVariableGenes,
  classifyCondition,
  TypeProgress,
  PanCancerResult,
  COMPATIBLE_CANCER_TYPES,
} from '../utils/panCancerLoader';
import { standardize } from '../utils/dataLoader';
import { computePCA, computeUMAP } from '../utils/mlUtils';
import { ScatterPoint } from '../types';

const CANCER_COLOR = d3.scaleOrdinal(
  COMPATIBLE_CANCER_TYPES.map(ct => ct.replace('/', '')),
  ['#4c78a8','#f58518','#e45756','#72b7b2','#54a24b','#eeca3b','#b279a2','#ff9da6','#9d755d','#bab0ac','#dc0ab4']
);

const CONDITION_COLOR: Record<string, string> = {
  Normal: '#54a24b',
  Tumor:  '#e45756',
};

// ─── Loading screen ───────────────────────────────────────────────────────────

const LoadingScreen: React.FC<{
  progress: TypeProgress[];
  onStart: () => void;
  started: boolean;
}> = ({ progress, onStart, started }) => {
  const done = progress.filter(p => p.status === 'done').length;
  const total = progress.length;
  const pct = Math.round((done / total) * 100);
  const allSettled = progress.every(p => p.status === 'done' || p.status === 'error');
  return (
    <div className="pancancer-loading">
      <h2>Pan-Cancer View</h2>
      <p className="pancancer-subtitle">
        Combina {total} tipos de câncer (Affymetrix U133 family) num único espaço dimensional.
      </p>
      {!started ? (
        <button className="pancancer-start-btn" onClick={onStart}>Carregar todos os datasets</button>
      ) : (
        <>
          <div className="progress-bar-track">
            <div className="progress-bar-fill" style={{ width: `${pct}%` }} />
          </div>
          <p className="progress-label">{done} / {total} carregados</p>
          <div className="type-progress-list">
            {progress.map(p => (
              <div key={p.name} className={`type-progress-item status-${p.status}`}>
                <span className="type-progress-icon">
                  {p.status === 'pending' && '○'}
                  {p.status === 'loading' && <span className="spinner-tiny" />}
                  {p.status === 'done' && '✓'}
                  {p.status === 'error' && '✗'}
                </span>
                <span className="type-progress-name" style={{ color: CANCER_COLOR(p.name) }}>{p.name}</span>
                {p.status === 'done' && <span className="type-progress-samples">{p.samples} samples</span>}
                {p.status === 'error' && <span className="type-progress-err">{p.error}</span>}
              </div>
            ))}
          </div>
          {!allSettled && <p className="progress-note">Fazendo download em paralelo (datasets ~35–79MB cada)…</p>}
        </>
      )}
    </div>
  );
};

// ─── D3 Scatter with convex hulls + labels ────────────────────────────────────

interface ScatterProps {
  points: ScatterPoint[];
  title: string;
  xLabel: string;
  yLabel: string;
  samplesPerType: Record<string, number>;
  colorFn?: (label: string) => string;
  showHulls?: boolean;
  showLabels?: boolean;
  // Context outlines drawn under dots (e.g., cancer-type hulls on the condition UMAP)
  outlinePoints?: ScatterPoint[];
  outlineColorFn?: (label: string) => string;
  // Synchronized hover
  hoveredIdx?: number | null;
  onHover?: (idx: number | null) => void;
}

const PanCancerScatter: React.FC<ScatterProps> = ({
  points, title, xLabel, yLabel, samplesPerType,
  colorFn, showHulls = true, showLabels = true,
  outlinePoints, outlineColorFn,
  hoveredIdx, onHover,
}) => {
  const getColor = colorFn ?? ((l: string) => CANCER_COLOR(l));
  const svgRef = useRef<SVGSVGElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const onHoverRef = useRef(onHover);
  useEffect(() => { onHoverRef.current = onHover; }, [onHover]);

  // Main draw effect — only re-runs when data/config changes, not on hover
  useEffect(() => {
    if (!svgRef.current || !points.length) return;

    const W = 820, H = 500;
    const margin = { top: 36, right: 160, bottom: 48, left: 52 };
    const innerW = W - margin.left - margin.right;
    const innerH = H - margin.top - margin.bottom;

    const svg = d3.select(svgRef.current)
      .attr('viewBox', `0 0 ${W} ${H}`)
      .style('width', '100%')
      .style('height', 'auto');
    svg.selectAll('*').remove();

    const clipId = `clip-${title.replace(/\W/g, '')}`;
    svg.append('defs').append('clipPath').attr('id', clipId)
      .append('rect').attr('width', innerW).attr('height', innerH);

    const root = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

    const pad = ([lo, hi]: [number, number]): [number, number] => {
      const r = (hi - lo) * 0.07;
      return [lo - r, hi + r];
    };
    const x = d3.scaleLinear().domain(pad(d3.extent(points, p => p.x) as [number, number])).range([0, innerW]);
    const y = d3.scaleLinear().domain(pad(d3.extent(points, p => p.y) as [number, number])).range([innerH, 0]);

    const xAxis = root.append('g').attr('class', 'axis').attr('transform', `translate(0,${innerH})`).call(d3.axisBottom(x).ticks(5));
    const yAxis = root.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5));
    root.append('text').attr('class', 'axis-label').attr('x', innerW / 2).attr('y', innerH + 38).attr('text-anchor', 'middle').text(xLabel);
    root.append('text').attr('class', 'axis-label').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -40).attr('text-anchor', 'middle').text(yLabel);
    root.append('text').attr('class', 'chart-title-text').attr('x', innerW / 2).attr('y', -14).attr('text-anchor', 'middle').text(title);

    const contentGroup = root.append('g').attr('clip-path', `url(#${clipId})`);
    const outlineHullGroup = contentGroup.append('g').attr('class', 'outline-hulls');
    const hullGroup = contentGroup.append('g').attr('class', 'hulls');
    const labelGroup = contentGroup.append('g').attr('class', 'cluster-labels');
    const dotsGroup = contentGroup.append('g').attr('class', 'dots');

    const tooltip = d3.select(tooltipRef.current);
    const groups = d3.group(points, p => p.label);

    const buildHullPath = (pts: ScatterPoint[], xs: d3.ScaleLinear<number,number>, ys: d3.ScaleLinear<number,number>, expand = 10) => {
      const screenPts = pts.map(p => [xs(p.x), ys(p.y)] as [number, number]);
      const hull = d3.polygonHull(screenPts);
      if (!hull) return null;
      const cx = d3.mean(hull, p => p[0])!;
      const cy = d3.mean(hull, p => p[1])!;
      const expanded = hull.map(([px, py]) => {
        const dx = px - cx, dy = py - cy;
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        return [px + (dx / len) * expand, py + (dy / len) * expand] as [number, number];
      });
      return `M${expanded.map(p => p.join(',')).join('L')}Z`;
    };

    const draw = (xs: d3.ScaleLinear<number,number>, ys: d3.ScaleLinear<number,number>) => {
      // Context outline hulls (e.g., cancer-type boundaries on condition UMAP)
      if (outlinePoints && outlineColorFn) {
        outlineHullGroup.selectAll('path').remove();
        const outlineGroups = d3.group(outlinePoints, p => p.label);
        outlineGroups.forEach((pts, label) => {
          if (pts.length < 3) return;
          const d = buildHullPath(pts, xs, ys, 12);
          if (!d) return;
          outlineHullGroup.append('path')
            .attr('d', d)
            .attr('fill', 'none')
            .attr('stroke', outlineColorFn(label))
            .attr('stroke-opacity', 0.45)
            .attr('stroke-width', 1.5)
            .attr('stroke-dasharray', '5,3')
            .attr('stroke-linejoin', 'round');
        });
      }

      // Solid hulls per group
      if (showHulls) {
        hullGroup.selectAll('path').remove();
        groups.forEach((pts, label) => {
          if (pts.length < 3) return;
          const d = buildHullPath(pts, xs, ys, 10);
          if (!d) return;
          hullGroup.append('path')
            .attr('d', d)
            .attr('fill', getColor(label))
            .attr('fill-opacity', 0.10)
            .attr('stroke', getColor(label))
            .attr('stroke-opacity', 0.55)
            .attr('stroke-width', 1.5)
            .attr('stroke-linejoin', 'round');
        });
      }

      // Cluster labels at centroid
      if (showLabels) {
        labelGroup.selectAll('text').remove();
        groups.forEach((pts, label) => {
          const cx = d3.mean(pts, p => xs(p.x))!;
          const cy = d3.mean(pts, p => ys(p.y))!;
          labelGroup.append('text')
            .attr('x', cx).attr('y', cy - 12)
            .attr('text-anchor', 'middle')
            .attr('font-size', 11)
            .attr('font-weight', '700')
            .attr('fill', getColor(label))
            .attr('paint-order', 'stroke')
            .attr('stroke', '#0f1117')
            .attr('stroke-width', 3)
            .text(label);
        });
      }

      // Dots
      dotsGroup.selectAll<SVGCircleElement, ScatterPoint>('circle.dot')
        .data(points)
        .join('circle')
        .attr('class', 'dot')
        .attr('data-idx', (_, i) => i)
        .attr('cx', p => xs(p.x))
        .attr('cy', p => ys(p.y))
        .attr('r', 3)
        .attr('fill', p => getColor(p.label))
        .attr('opacity', 0.65)
        .attr('stroke', '#0f1117')
        .attr('stroke-width', 0.3)
        .on('mouseenter', function(event, p) {
          const idx = +d3.select(this).attr('data-idx');
          onHoverRef.current?.(idx);
          d3.select(this).raise();
          const container = svgRef.current?.parentElement;
          if (!container) return;
          const rect = container.getBoundingClientRect();
          tooltip.style('display', 'block')
            .html(`<strong>${p.label}</strong>${p.meta ? ` · ${p.meta}` : ''}<br/><span style="color:#aaa;font-size:11px">${p.x.toFixed(2)}, ${p.y.toFixed(2)}</span>`)
            .style('left', `${event.clientX - rect.left + 14}px`)
            .style('top', `${event.clientY - rect.top - 30}px`);
        })
        .on('mousemove', function(event) {
          const container = svgRef.current?.parentElement;
          if (!container) return;
          const rect = container.getBoundingClientRect();
          tooltip.style('left', `${event.clientX - rect.left + 14}px`)
                 .style('top', `${event.clientY - rect.top - 30}px`);
        })
        .on('mouseleave', function() {
          onHoverRef.current?.(null);
          tooltip.style('display', 'none');
        });
    };

    draw(x, y);

    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.4, 30])
      .on('zoom', event => {
        const t = event.transform;
        const nx = t.rescaleX(x), ny = t.rescaleY(y);
        xAxis.call(d3.axisBottom(nx).ticks(5));
        yAxis.call(d3.axisLeft(ny).ticks(5));
        draw(nx, ny);
      });
    svg.call(zoom);
    svg.on('dblclick.zoom', () => svg.transition().duration(400).call(zoom.transform, d3.zoomIdentity));

    // Legend
    const legend = root.append('g').attr('transform', `translate(${innerW + 14}, 0)`);
    [...groups.keys()].sort().forEach((t, i) => {
      const g = legend.append('g').attr('transform', `translate(0,${i * 22})`);
      g.append('circle').attr('r', 6).attr('fill', getColor(t));
      g.append('text').attr('x', 12).attr('y', 5).attr('class', 'legend-text')
        .text(`${t} (${samplesPerType[t] ?? 0})`);
    });

  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, outlinePoints, title, xLabel, yLabel, samplesPerType, showHulls, showLabels]);

  // Lightweight hover highlight — does NOT re-run main D3 effect
  useEffect(() => {
    if (!svgRef.current) return;
    d3.select(svgRef.current)
      .selectAll<SVGCircleElement, ScatterPoint>('circle.dot')
      .attr('r', function() {
        return +d3.select(this).attr('data-idx') === hoveredIdx ? 6 : 3;
      })
      .attr('opacity', function() {
        if (hoveredIdx == null) return 0.65;
        return +d3.select(this).attr('data-idx') === hoveredIdx ? 1 : 0.25;
      })
      .attr('stroke', function() {
        return +d3.select(this).attr('data-idx') === hoveredIdx ? '#fff' : '#0f1117';
      })
      .attr('stroke-width', function() {
        return +d3.select(this).attr('data-idx') === hoveredIdx ? 1.5 : 0.3;
      });
  }, [hoveredIdx]);

  return (
    <div style={{ position: 'relative' }}>
      <svg ref={svgRef} />
      <div ref={tooltipRef} className="d3-tooltip"
        style={{ display: 'none', position: 'absolute', pointerEvents: 'none' }} />
    </div>
  );
};

// ─── Main Pan-Cancer View ─────────────────────────────────────────────────────

type Stage = 'idle' | 'loading' | 'computing' | 'done' | 'error';
type Metric = 'euclidean' | 'cosine';

interface UMAPParams { nNeighbors: number; minDist: number; metric: Metric; }
const DEFAULT_UMAP: UMAPParams = { nNeighbors: 30, minDist: 0.05, metric: 'cosine' };

export const PanCancerView: React.FC = () => {
  const [stage, setStage] = useState<Stage>('idle');
  const [progress, setProgress] = useState<TypeProgress[]>(
    COMPATIBLE_CANCER_TYPES.map(ct => ({ name: ct.replace('/', ''), status: 'pending' as const }))
  );
  const [result, setResult] = useState<PanCancerResult | null>(null);
  const [pcaPoints, setPcaPoints]       = useState<ScatterPoint[]>([]);
  const [umapPoints, setUmapPoints]     = useState<ScatterPoint[]>([]);
  const [umapCondPoints, setUmapCondPoints] = useState<ScatterPoint[]>([]);
  const [topK, setTopK]   = useState(2000);
  const [umap, setUmap]   = useState<UMAPParams>(DEFAULT_UMAP);
  const [computeStatus, setComputeStatus] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const runML = useCallback(async (res: PanCancerResult, k: number, umapParams: UMAPParams) => {
    setStage('computing');

    setComputeStatus('Selecionando genes mais variáveis…');
    const { matrix: filtered } = selectTopVariableGenes(res.matrix, res.genes, k);

    setComputeStatus('Normalizando…');
    const normalized = standardize(filtered);

    setComputeStatus('PCA 2D…');
    setPcaPoints(computePCA(normalized, res.labels));

    setComputeStatus(`UMAP (n_neighbors=${umapParams.nNeighbors}, min_dist=${umapParams.minDist}, metric=${umapParams.metric})…`);
    const pca50 = computePCA50(normalized);
    const embedding = await computeUMAP(pca50, res.labels, umapParams.nNeighbors, umapParams.minDist, umapParams.metric);
    setUmapPoints(embedding);

    const conditions = res.sampleTypes.map(classifyCondition);
    setUmapCondPoints(embedding.map((pt, i) => ({
      ...pt,
      label: conditions[i],
      meta: res.labels[i],  // cancer type shown in tooltip
    })));

    setStage('done');
    setComputeStatus('');
  }, []);

  const handleStart = async () => {
    setStage('loading');
    try {
      const res = await loadPanCancerData(updates => setProgress(updates));
      setResult(res);
      await runML(res, topK, umap);
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
      setStage('error');
    }
  };

  const handleRecompute = () => {
    if (result) runML(result, topK, umap);
  };

  if (stage === 'idle' || stage === 'loading') {
    return <LoadingScreen progress={progress} onStart={handleStart} started={stage === 'loading'} />;
  }
  if (stage === 'error') {
    return (
      <div className="pancancer-loading">
        <h2>Erro ao carregar dados</h2>
        <p style={{ color: '#e45756' }}>{errorMsg}</p>
        <button className="pancancer-start-btn" onClick={() => { setStage('idle'); setErrorMsg(''); }}>
          Tentar novamente
        </button>
      </div>
    );
  }
  if (stage === 'computing') {
    return (
      <div className="pancancer-loading">
        <h2>Computando embeddings…</h2>
        <div className="spinner" style={{ margin: '24px auto' }} />
        <p className="progress-note">{computeStatus}</p>
      </div>
    );
  }

  const totalSamples = Object.values(result!.samplesPerType).reduce((a, b) => a + b, 0);
  const condCounts = umapCondPoints.reduce((acc, p) => {
    acc[p.label] = (acc[p.label] ?? 0) + 1; return acc;
  }, {} as Record<string, number>);

  return (
    <div className="pancancer-done">
      <div className="pancancer-header">
        <div>
          <h2>Pan-Cancer — {Object.keys(result!.samplesPerType).length} tipos · {totalSamples} amostras · {result!.genes.length.toLocaleString()} genes comuns</h2>
          <p className="pancancer-subtitle">top {topK.toLocaleString()} genes variáveis → PCA 50D → UMAP 2D</p>
        </div>

        <div className="pancancer-controls">
          <label className="umap-ctrl-label">Genes
            <select value={topK} onChange={e => setTopK(Number(e.target.value))} className="sidebar-select umap-ctrl-select">
              {[500, 1000, 2000, 5000].map(v => <option key={v} value={v}>{v.toLocaleString()}</option>)}
            </select>
          </label>

          <label className="umap-ctrl-label">n_neighbors
            <select value={umap.nNeighbors} onChange={e => setUmap(u => ({ ...u, nNeighbors: Number(e.target.value) }))} className="sidebar-select umap-ctrl-select">
              {[10, 15, 20, 30, 50, 75].map(v => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>

          <label className="umap-ctrl-label">min_dist
            <select value={umap.minDist} onChange={e => setUmap(u => ({ ...u, minDist: Number(e.target.value) }))} className="sidebar-select umap-ctrl-select">
              {[0.0, 0.01, 0.05, 0.1, 0.2, 0.5].map(v => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>

          <label className="umap-ctrl-label">metric
            <select value={umap.metric} onChange={e => setUmap(u => ({ ...u, metric: e.target.value as Metric }))} className="sidebar-select umap-ctrl-select">
              <option value="cosine">cosine</option>
              <option value="euclidean">euclidean</option>
            </select>
          </label>

          <button className="pancancer-start-btn" style={{ padding: '7px 18px' }} onClick={handleRecompute}>
            Recomputar
          </button>
        </div>
      </div>

      <div className="pancancer-charts">
        <div className="pancancer-row">
          <div className="chart-card">
            <div className="chart-card-header">
              <h2 className="chart-title">UMAP — por Tipo de Câncer</h2>
              <p className="chart-desc">Hulls + labels por tipo · scroll zoom · drag pan · duplo-clique reset</p>
            </div>
            <div className="chart-body">
              <PanCancerScatter
                points={umapPoints} title="UMAP — Tipo de Câncer"
                xLabel="UMAP 1" yLabel="UMAP 2"
                samplesPerType={result!.samplesPerType}
                colorFn={CANCER_COLOR}
                showHulls showLabels
                hoveredIdx={hoveredIdx} onHover={setHoveredIdx}
              />
            </div>
          </div>

          <div className="chart-card">
            <div className="chart-card-header">
              <h2 className="chart-title">UMAP — Normal vs Tumor</h2>
              <p className="chart-desc">Contornos = tipo de câncer · pontos = normal (verde) / tumor (vermelho)</p>
            </div>
            <div className="chart-body">
              <PanCancerScatter
                points={umapCondPoints} title="UMAP — Normal vs Tumor"
                xLabel="UMAP 1" yLabel="UMAP 2"
                samplesPerType={condCounts}
                colorFn={(l: string) => CONDITION_COLOR[l] ?? '#aaa'}
                showHulls={false} showLabels={false}
                outlinePoints={umapPoints}
                outlineColorFn={CANCER_COLOR}
                hoveredIdx={hoveredIdx} onHover={setHoveredIdx}
              />
            </div>
          </div>
        </div>

        <div className="chart-card">
          <div className="chart-card-header">
            <h2 className="chart-title">PCA — Pan-Cancer</h2>
            <p className="chart-desc">PC1 vs PC2 · separação linear entre tipos de câncer</p>
          </div>
          <div className="chart-body">
            <PanCancerScatter
              points={pcaPoints} title="PCA — Pan-Cancer"
              xLabel="PC1" yLabel="PC2"
              samplesPerType={result!.samplesPerType}
              colorFn={CANCER_COLOR}
              showHulls showLabels
            />
          </div>
        </div>
      </div>
    </div>
  );
};

function computePCA50(normalizedData: number[][]): number[][] {
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const { PCA } = require('ml-pca');
    const pca = new PCA(normalizedData);
    const nComp = Math.min(50, normalizedData[0]?.length ?? 2, normalizedData.length - 1);
    const proj = pca.predict(normalizedData, { nComponents: nComp }) as unknown as { data: number[][] };
    return proj.data;
  } catch {
    return normalizedData;
  }
}
