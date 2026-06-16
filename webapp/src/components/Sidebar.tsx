import React, { useState } from 'react';
import { DatasetMap, AppParams, DataRow } from '../types';

interface Props {
  cancerTypes: string[];
  selectedCancerType: string;
  onSelectCancerType: (ct: string) => void;
  datasets: DatasetMap;
  selectedDataset: string;
  onSelectDataset: (ds: string) => void;
  loadingDatasets: boolean;
  loadingData: boolean;
  data: DataRow[];
  geneColumns: string[];
  params: AppParams;
  onParamsChange: (p: Partial<AppParams>) => void;
  topGenes: string[];
  computingTopGenes: boolean;
}

export const Sidebar: React.FC<Props> = ({
  cancerTypes,
  selectedCancerType,
  onSelectCancerType,
  datasets,
  selectedDataset,
  onSelectDataset,
  loadingDatasets,
  loadingData,
  data,
  geneColumns,
  params,
  onParamsChange,
  topGenes,
  computingTopGenes,
}) => {
  const [collapsed, setCollapsed] = useState(false);

  if (collapsed) {
    return (
      <aside className="sidebar sidebar-collapsed">
        <button className="sidebar-toggle" onClick={() => setCollapsed(false)} title="Expand sidebar">&#9658;</button>
      </aside>
    );
  }

  const datasetKeys = Object.keys(datasets);

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <span className="sidebar-title">CuMiDaVis</span>
        <button className="sidebar-toggle" onClick={() => setCollapsed(true)} title="Collapse sidebar">&#9668;</button>
      </div>

      <section className="sidebar-section">
        <h3>1. Cancer Type</h3>
        {cancerTypes.length === 0 ? (
          <div className="spinner-inline" />
        ) : (
          <select
            value={selectedCancerType}
            onChange={e => onSelectCancerType(e.target.value)}
            className="sidebar-select"
          >
            {cancerTypes.map(ct => <option key={ct} value={ct}>{ct}</option>)}
          </select>
        )}
      </section>

      <section className="sidebar-section">
        <h3>2. Dataset</h3>
        {loadingDatasets ? (
          <div className="spinner-inline" />
        ) : datasetKeys.length === 0 ? (
          <div className="sidebar-info">No datasets found</div>
        ) : (
          <select
            value={selectedDataset}
            onChange={e => onSelectDataset(e.target.value)}
            className="sidebar-select"
          >
            {datasetKeys.map(k => <option key={k} value={k}>{k}</option>)}
          </select>
        )}
        {loadingData && <div className="sidebar-info"><div className="spinner-inline" /> Loading data...</div>}
      </section>

      {data.length > 0 && (
        <>
          <section className="sidebar-section sidebar-summary">
            <h3>Dataset Summary</h3>
            <ul>
              <li><strong>Cancer type:</strong> {selectedCancerType}</li>
              <li><strong>Dataset:</strong> {selectedDataset}</li>
              <li><strong>Genes available:</strong> {geneColumns.length}</li>
              <li><strong>Samples:</strong> {data.length}</li>
            </ul>
          </section>

          <section className="sidebar-section">
            <h3>3. Gene Configuration</h3>
            <label className="sidebar-checkbox">
              <input
                type="checkbox"
                checked={params.useTopGenes}
                onChange={e => onParamsChange({ useTopGenes: e.target.checked, useAllGenes: false })}
              />
              {' '}Use Top 10 Most Impactful Genes
            </label>
            {computingTopGenes && <div className="sidebar-info"><div className="spinner-inline" /> Computing...</div>}
            {params.useTopGenes && topGenes.length > 0 && (
              <div className="sidebar-info small">Top genes: {topGenes.join(', ')}</div>
            )}

            {!params.useTopGenes && (
              <>
                <label className="sidebar-checkbox" style={{ marginTop: 8 }}>
                  <input
                    type="checkbox"
                    checked={params.useAllGenes}
                    onChange={e => onParamsChange({ useAllGenes: e.target.checked })}
                  />
                  {' '}Use All Genes
                </label>

                {!params.useAllGenes && (
                  <div style={{ marginTop: 8 }}>
                    <label className="sidebar-label">Select Genes:</label>
                    <select
                      multiple
                      className="sidebar-select"
                      style={{ height: 120 }}
                      value={params.selectedGenes}
                      onChange={e => {
                        const vals = Array.from(e.target.selectedOptions).map(o => o.value);
                        onParamsChange({ selectedGenes: vals });
                      }}
                    >
                      {geneColumns.slice(0, 200).map(g => (
                        <option key={g} value={g}>{g}</option>
                      ))}
                    </select>
                    <div className="sidebar-info small">{geneColumns.length > 200 ? `(showing first 200 of ${geneColumns.length})` : ''}</div>
                  </div>
                )}
              </>
            )}
          </section>

          <section className="sidebar-section">
            <h3>4. Dimensionality Reduction</h3>
            <SliderField
              label={`t-SNE Perplexity: ${params.perplexity}`}
              min={5} max={50} step={1}
              value={params.perplexity}
              onChange={v => onParamsChange({ perplexity: v })}
            />
            <SliderField
              label={`UMAP Neighbors: ${params.nNeighbors}`}
              min={5} max={50} step={1}
              value={params.nNeighbors}
              onChange={v => onParamsChange({ nNeighbors: v })}
            />
            <SliderField
              label={`UMAP Min Dist: ${params.minDist.toFixed(2)}`}
              min={0} max={1} step={0.05}
              value={params.minDist}
              onChange={v => onParamsChange({ minDist: v })}
            />
          </section>

          <section className="sidebar-section">
            <h3>5. Advanced Graph Settings</h3>
            <SliderField
              label={`Heatmap Genes: ${params.heatmapLimit}`}
              min={5} max={Math.min(100, geneColumns.length)} step={1}
              value={params.heatmapLimit}
              onChange={v => onParamsChange({ heatmapLimit: v })}
            />
            <SliderField
              label={`Scatter Matrix Genes: ${params.scatterplotLimit}`}
              min={2} max={5} step={1}
              value={params.scatterplotLimit}
              onChange={v => onParamsChange({ scatterplotLimit: v })}
            />

            <label className="sidebar-label" style={{ marginTop: 8 }}>Gene for Violin Plot:</label>
            <select
              className="sidebar-select"
              value={params.selectedGeneForViolin}
              onChange={e => onParamsChange({ selectedGeneForViolin: e.target.value })}
            >
              {geneColumns.slice(0, 100).map(g => (
                <option key={g} value={g}>{g}</option>
              ))}
            </select>
          </section>
        </>
      )}
    </aside>
  );
};

interface SliderProps {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}

const SliderField: React.FC<SliderProps> = ({ label, min, max, step, value, onChange }) => (
  <div className="sidebar-slider">
    <label className="sidebar-label">{label}</label>
    <input
      type="range"
      min={min} max={max} step={step}
      value={value}
      onChange={e => onChange(Number(e.target.value))}
      className="slider"
    />
  </div>
);
