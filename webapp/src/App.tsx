import React, { useState, useEffect, useCallback } from 'react';
import { Sidebar } from './components/Sidebar';
import { Dashboard } from './components/Dashboard';
import { PanCancerView } from './components/PanCancerView';
import { DataRow, DatasetMap, ScatterPoint, AppParams } from './types';
import {
  fetchCancerTypes,
  fetchDatasetsForCancerType,
  loadData,
  getGeneColumns,
  standardize,
  getNumericMatrix,
} from './utils/dataLoader';
import { computePCA, computeTSNE, computeUMAP, getTopGenes } from './utils/mlUtils';

const DEFAULT_PARAMS: AppParams = {
  perplexity: 30,
  nNeighbors: 15,
  minDist: 0.1,
  heatmapLimit: 30,
  selectedGeneForViolin: '',
  scatterplotLimit: 3,
  useTopGenes: false,
  useAllGenes: true,
  selectedGenes: [],
};

type AppTab = 'single' | 'pancancer';

function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('single');
  const [cancerTypes, setCancerTypes] = useState<string[]>([]);
  const [selectedCancerType, setSelectedCancerType] = useState<string>('');
  const [datasets, setDatasets] = useState<DatasetMap>({});
  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [data, setData] = useState<DataRow[]>([]);
  const [geneColumns, setGeneColumns] = useState<string[]>([]);
  const [params, setParams] = useState<AppParams>(DEFAULT_PARAMS);
  const [activeGenes, setActiveGenes] = useState<string[]>([]);
  const [topGenes, setTopGenes] = useState<string[]>([]);
  const [computingTopGenes, setComputingTopGenes] = useState(false);

  const [pcaPoints, setPcaPoints] = useState<ScatterPoint[]>([]);
  const [tsnePoints, setTsnePoints] = useState<ScatterPoint[]>([]);
  const [umapPoints, setUmapPoints] = useState<ScatterPoint[]>([]);
  const [tsneLoading, setTsneLoading] = useState(false);
  const [umapLoading, setUmapLoading] = useState(false);
  const [computingML, setComputingML] = useState(false);

  const [loadingDatasets, setLoadingDatasets] = useState(false);
  const [loadingData, setLoadingData] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load cancer types on mount
  useEffect(() => {
    fetchCancerTypes()
      .then(types => {
        const filtered = types.filter(t => t && t !== '..' && t !== '.');
        setCancerTypes(filtered);
        if (filtered.length > 0) setSelectedCancerType(filtered[0]);
      })
      .catch(e => setError(`Failed to load cancer types: ${e.message}`));
  }, []);

  // Load datasets when cancer type changes
  useEffect(() => {
    if (!selectedCancerType) return;
    setLoadingDatasets(true);
    setDatasets({});
    setSelectedDataset('');
    setData([]);
    setActiveGenes([]);
    fetchDatasetsForCancerType(selectedCancerType)
      .then(ds => {
        setDatasets(ds);
        const keys = Object.keys(ds);
        if (keys.length > 0) setSelectedDataset(keys[0]);
      })
      .catch(e => setError(`Failed to load datasets: ${e.message}`))
      .finally(() => setLoadingDatasets(false));
  }, [selectedCancerType]);

  // Load data when dataset changes
  useEffect(() => {
    if (!selectedDataset || !datasets[selectedDataset]) return;
    setLoadingData(true);
    setData([]);
    setActiveGenes([]);
    setPcaPoints([]);
    setTsnePoints([]);
    setUmapPoints([]);
    loadData(datasets[selectedDataset])
      .then(rows => {
        setData(rows);
        const genes = getGeneColumns(rows);
        setGeneColumns(genes);
        setParams(prev => ({
          ...prev,
          selectedGenes: genes,
          selectedGeneForViolin: genes[0] || '',
          heatmapLimit: Math.min(30, genes.length),
        }));
        setActiveGenes(genes);
      })
      .catch(e => setError(`Failed to load data: ${e.message}`))
      .finally(() => setLoadingData(false));
  }, [selectedDataset, datasets]);

  // Recompute activeGenes when gene config changes
  useEffect(() => {
    if (!data.length) return;
    if (params.useTopGenes) {
      setActiveGenes(topGenes.length > 0 ? topGenes : geneColumns.slice(0, 10));
    } else if (params.useAllGenes) {
      setActiveGenes(geneColumns);
    } else {
      setActiveGenes(params.selectedGenes.length > 0 ? params.selectedGenes : geneColumns.slice(0, 10));
    }
  }, [params.useTopGenes, params.useAllGenes, params.selectedGenes, topGenes, geneColumns, data]);

  // Compute top genes when checkbox activated
  useEffect(() => {
    if (!params.useTopGenes || !data.length) return;
    setComputingTopGenes(true);
    getTopGenes(data, 10)
      .then(genes => {
        setTopGenes(genes);
        setActiveGenes(genes);
        setParams(prev => ({ ...prev, selectedGeneForViolin: genes[0] || prev.selectedGeneForViolin }));
      })
      .catch(e => console.error('getTopGenes error:', e))
      .finally(() => setComputingTopGenes(false));
  }, [params.useTopGenes, data]);

  // Run ML when activeGenes or DR params change
  const runML = useCallback(async () => {
    if (!data.length || !activeGenes.length) return;
    setComputingML(true);
    setPcaPoints([]);
    setTsnePoints([]);
    setUmapPoints([]);

    const labels = data.map(r => r.type as string);
    // Use up to 200 genes for DR to keep it manageable
    const genesForDR = activeGenes.slice(0, 200);
    const matrix = getNumericMatrix(data, genesForDR);
    const normalized = standardize(matrix);

    try {
      const pca = computePCA(normalized, labels);
      setPcaPoints(pca);
    } catch (e) { console.error('PCA failed:', e); }

    setTsneLoading(true);
    try {
      const tsne = await computeTSNE(normalized, labels, params.perplexity);
      setTsnePoints(tsne);
    } catch (e) { console.error('t-SNE failed:', e); }
    finally { setTsneLoading(false); }

    setUmapLoading(true);
    try {
      const umap = await computeUMAP(normalized, labels, params.nNeighbors, params.minDist);
      setUmapPoints(umap);
    } catch (e) { console.error('UMAP failed:', e); }
    finally { setUmapLoading(false); }

    setComputingML(false);
  }, [data, activeGenes, params.perplexity, params.nNeighbors, params.minDist]);

  useEffect(() => {
    if (data.length && activeGenes.length) {
      runML();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, activeGenes, params.perplexity, params.nNeighbors, params.minDist]);

  const handleParamsChange = (partial: Partial<AppParams>) => {
    setParams(prev => ({ ...prev, ...partial }));
  };

  // Update selectedGeneForViolin when activeGenes changes
  useEffect(() => {
    if (activeGenes.length && !activeGenes.includes(params.selectedGeneForViolin)) {
      setParams(prev => ({ ...prev, selectedGeneForViolin: activeGenes[0] }));
    }
  }, [activeGenes]);

  return (
    <div className="app">
      {error && (
        <div className="error-banner">
          {error}
          <button onClick={() => setError(null)}>Dismiss</button>
        </div>
      )}

      <div className="tab-bar">
        <button
          className={`tab-btn${activeTab === 'single' ? ' tab-active' : ''}`}
          onClick={() => setActiveTab('single')}
        >
          Dataset Individual
        </button>
        <button
          className={`tab-btn${activeTab === 'pancancer' ? ' tab-active' : ''}`}
          onClick={() => setActiveTab('pancancer')}
        >
          Pan-Cancer ✦
        </button>
      </div>

      {activeTab === 'single' ? (
        <div className="single-view">
          <Sidebar
            cancerTypes={cancerTypes}
            selectedCancerType={selectedCancerType}
            onSelectCancerType={setSelectedCancerType}
            datasets={datasets}
            selectedDataset={selectedDataset}
            onSelectDataset={setSelectedDataset}
            loadingDatasets={loadingDatasets}
            loadingData={loadingData}
            data={data}
            geneColumns={geneColumns}
            params={params}
            onParamsChange={handleParamsChange}
            topGenes={topGenes}
            computingTopGenes={computingTopGenes}
          />
          <Dashboard
            data={data}
            params={params}
            selectedGenes={activeGenes}
            pcaPoints={pcaPoints}
            tsnePoints={tsnePoints}
            umapPoints={umapPoints}
            tsneLoading={tsneLoading}
            umapLoading={umapLoading}
            computingML={computingML}
            datasetName={selectedDataset}
          />
        </div>
      ) : (
        <main className="pancancer-main">
          <PanCancerView />
        </main>
      )}
    </div>
  );
}

export default App;
