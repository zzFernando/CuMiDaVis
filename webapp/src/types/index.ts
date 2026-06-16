export interface DataRow {
  sample_id: string;
  type: string;
  [gene: string]: string | number;
}

export interface ScatterPoint {
  x: number;
  y: number;
  label: string;
  meta?: string;
}

export interface DatasetMap {
  [name: string]: string; // name -> url
}

export interface AppParams {
  perplexity: number;
  nNeighbors: number;
  minDist: number;
  heatmapLimit: number;
  selectedGeneForViolin: string;
  scatterplotLimit: number;
  useTopGenes: boolean;
  useAllGenes: boolean;
  selectedGenes: string[];
}
