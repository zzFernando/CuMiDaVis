import { loadData, fetchDatasetsForCancerType } from './dataLoader';

// Only the 11 cancer types on Affymetrix U133 family (probe IDs compatible)
export const COMPATIBLE_CANCER_TYPES = [
  'Bladder/', 'Brain/', 'Breast/', 'Colorectal/', 'Gastric/',
  'Leukemia/', 'Liver/', 'Lung/', 'Pancreatic/', 'Renal/', 'Throat/',
];

export type LoadStatus = 'pending' | 'loading' | 'done' | 'error';

export interface TypeProgress {
  name: string;
  status: LoadStatus;
  samples?: number;
  error?: string;
}

export interface PanCancerResult {
  matrix: number[][];
  labels: string[];       // cancer organ type (e.g., "Bladder")
  sampleTypes: string[];  // original CSV type field (e.g., "normal_urothelia")
  sampleIds: string[];
  genes: string[];
  samplesPerType: Record<string, number>;
}

export function classifyCondition(sampleType: string): 'Normal' | 'Tumor' {
  const t = sampleType.toLowerCase();
  if (
    t.includes('normal') || t.includes('control') ||
    t.includes('healthy') || t.includes('non-tumor') ||
    t.includes('nontumor') || t.includes('adjacent')
  ) return 'Normal';
  return 'Tumor';
}

type ProgressFn = (updates: TypeProgress[]) => void;

interface LoadedDataset {
  cancerType: string;
  genes: string[];
  matrix: number[][];
  labels: string[];
  sampleTypes: string[];
  sampleIds: string[];
}

export async function loadPanCancerData(onProgress: ProgressFn): Promise<PanCancerResult> {
  const progress: TypeProgress[] = COMPATIBLE_CANCER_TYPES.map(ct => ({
    name: ct.replace('/', ''),
    status: 'pending' as LoadStatus,
  }));

  const update = (name: string, patch: Partial<TypeProgress>) => {
    const idx = progress.findIndex(p => p.name === name);
    if (idx >= 0) progress[idx] = { ...progress[idx], ...patch };
    onProgress([...progress]);
  };

  const loaded: LoadedDataset[] = [];

  // Load all in parallel
  await Promise.all(
    COMPATIBLE_CANCER_TYPES.map(async (ct) => {
      const name = ct.replace('/', '');
      update(name, { status: 'loading' });
      try {
        const datasets = await fetchDatasetsForCancerType(ct);
        const keys = Object.keys(datasets);
        if (!keys.length) throw new Error('No datasets found');

        const data = await loadData(datasets[keys[0]]);
        if (!data.length) throw new Error('Empty dataset');

        const allCols = Object.keys(data[0]);
        const genes = allCols.filter(k => k !== 'sample_id' && k !== 'samples' && k !== 'type');
        const matrix = data.map(row => genes.map(g => Number(row[g]) || 0));
        const labels = data.map(() => name);
        const sampleTypes = data.map(row => String(row['type'] ?? ''));
        const sampleIds = data.map(row => String(row['samples'] ?? row['sample_id'] ?? ''));

        loaded.push({ cancerType: name, genes, matrix, labels, sampleTypes, sampleIds });
        update(name, { status: 'done', samples: data.length });
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        update(name, { status: 'error', error: msg });
      }
    })
  );

  if (!loaded.length) throw new Error('Failed to load any dataset');

  // Compute gene intersection across all loaded datasets
  let commonGenes = new Set(loaded[0].genes);
  for (const d of loaded.slice(1)) {
    const geneSet = new Set(d.genes);
    commonGenes = new Set([...commonGenes].filter(g => geneSet.has(g)));
  }
  const genes = [...commonGenes];

  // Build combined matrix restricted to common genes
  const allMatrix: number[][] = [];
  const allLabels: string[] = [];
  const allSampleTypes: string[] = [];
  const allSampleIds: string[] = [];
  const samplesPerType: Record<string, number> = {};

  for (const d of loaded) {
    const geneIndexMap = new Map(d.genes.map((g, i) => [g, i]));
    const geneIndices = genes.map(g => geneIndexMap.get(g)!);
    const subMatrix = d.matrix.map(row => geneIndices.map(i => row[i]));
    allMatrix.push(...subMatrix);
    allLabels.push(...d.labels);
    allSampleTypes.push(...d.sampleTypes);
    allSampleIds.push(...d.sampleIds);
    samplesPerType[d.cancerType] = d.matrix.length;
  }

  return {
    matrix: allMatrix,
    labels: allLabels,
    sampleTypes: allSampleTypes,
    sampleIds: allSampleIds,
    genes,
    samplesPerType,
  };
}

export function selectTopVariableGenes(
  matrix: number[][],
  genes: string[],
  k: number
): { matrix: number[][]; genes: string[] } {
  if (genes.length <= k) return { matrix, genes };

  const nGenes = genes.length;
  const means = new Array(nGenes).fill(0);
  matrix.forEach(row => row.forEach((v, j) => { means[j] += v; }));
  means.forEach((_, j) => { means[j] /= matrix.length; });

  const variances = new Array(nGenes).fill(0);
  matrix.forEach(row => row.forEach((v, j) => { variances[j] += (v - means[j]) ** 2; }));
  variances.forEach((_, j) => { variances[j] /= matrix.length; });

  const topIndices = variances
    .map((v, i) => ({ v, i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, k)
    .map(x => x.i);

  return {
    matrix: matrix.map(row => topIndices.map(i => row[i])),
    genes: topIndices.map(i => genes[i]),
  };
}
