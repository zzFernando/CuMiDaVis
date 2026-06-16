import { PCA } from 'ml-pca';
import { ScatterPoint, DataRow } from '../types';
import { getNumericMatrix, getGeneColumns } from './dataLoader';

export function computePCA(normalizedData: number[][], labels: string[]): ScatterPoint[] {
  try {
    const pca = new PCA(normalizedData);
    const projected = pca.predict(normalizedData, { nComponents: 2 }) as unknown as { data: number[][] };
    return projected.data.map((row: number[], i: number) => ({
      x: row[0], y: row[1], label: labels[i]
    }));
  } catch (e) {
    console.error('PCA error:', e);
    return [];
  }
}

export async function computeTSNE(
  normalizedData: number[][],
  labels: string[],
  perplexity: number
): Promise<ScatterPoint[]> {
  // @ts-ignore - tsne-js is CJS without types; handle both .default and module.exports forms
  const tsneModule = await import('tsne-js');
  const TSNE = tsneModule.default ?? tsneModule;
  const model = new TSNE({
    dim: 2,
    perplexity: Math.min(perplexity, Math.floor(normalizedData.length / 3) - 1),
    earlyExaggeration: 4.0,
    learningRate: 100,
    nIter: 300,
    metric: 'euclidean'
  });
  model.init({ data: normalizedData, type: 'dense' });
  model.run();
  const output: number[][] = model.getOutput();
  return output.map((row: number[], i: number) => ({ x: row[0], y: row[1], label: labels[i] }));
}

const cosineDistance = (a: number[], b: number[]): number => {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] ** 2; nb += b[i] ** 2; }
  return 1 - dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-10);
};

export async function computeUMAP(
  normalizedData: number[][],
  labels: string[],
  nNeighbors: number,
  minDist: number,
  metric: 'euclidean' | 'cosine' = 'euclidean'
): Promise<ScatterPoint[]> {
  const { UMAP } = await import('umap-js');
  const opts: Record<string, unknown> = {
    nNeighbors: Math.min(nNeighbors, normalizedData.length - 1),
    minDist,
    nComponents: 2,
  };
  if (metric === 'cosine') opts.distanceFn = cosineDistance;
  const umap = new UMAP(opts);
  const embedding = await umap.fitAsync(normalizedData);
  return embedding.map((row: number[], i: number) => ({ x: row[0], y: row[1], label: labels[i] }));
}

export async function getTopGenes(data: DataRow[], nGenes: number = 10): Promise<string[]> {
  const genes = getGeneColumns(data);
  const matrix = getNumericMatrix(data, genes);
  const labels = data.map(r => r.type as string);
  const uniqueLabels = [...new Set(labels)];
  const labelMap = Object.fromEntries(uniqueLabels.map((l, i) => [l, i]));
  const y = labels.map(l => labelMap[l]);

  const { RandomForestClassifier } = await import('ml-random-forest');
  const rf = new RandomForestClassifier({ nEstimators: 50, seed: 42 });
  rf.train(matrix, y);
  // ml-random-forest v2 uses featureImportance() as a method call
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const importances: number[] = (rf as any).featureImportance();

  const indexed = importances.map((v, i) => ({ v: isNaN(v) ? 0 : v, i }));
  indexed.sort((a, b) => b.v - a.v);
  return indexed.slice(0, nGenes).map(({ i }) => genes[i]);
}
