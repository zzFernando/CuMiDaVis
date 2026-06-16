import Papa from 'papaparse';
import { DataRow, DatasetMap } from '../types';

const BASE = '/api/cumida/Genes';

function parseDirectoryLinks(html: string, filter: (href: string) => boolean): string[] {
  const doc = new DOMParser().parseFromString(html, 'text/html');
  return Array.from(doc.querySelectorAll('a[href]'))
    .map(a => (a as HTMLAnchorElement).getAttribute('href')!)
    .filter(filter);
}

export async function fetchCancerTypes(): Promise<string[]> {
  const res = await fetch(`${BASE}/`);
  const html = await res.text();
  return parseDirectoryLinks(html, h => h.endsWith('/') && h !== '../' && h !== './');
}

export async function fetchDatasetsForCancerType(cancerType: string): Promise<DatasetMap> {
  const datasets: DatasetMap = {};
  const url = `${BASE}/${cancerType}/`;
  const res = await fetch(url);
  const html = await res.text();
  const links = parseDirectoryLinks(html, h => h.endsWith('.csv') || (h.endsWith('/') && h !== '../' && h !== './'));

  for (const href of links) {
    if (href.endsWith('.csv')) {
      const name = href.replace('.csv', '');
      datasets[name] = url + href;
    } else if (href.endsWith('/') && href !== '../') {
      const subUrl = url + href;
      const subRes = await fetch(subUrl);
      const subHtml = await subRes.text();
      const subLinks = parseDirectoryLinks(subHtml, h => h.endsWith('.csv'));
      for (const subHref of subLinks) {
        const name = subHref.replace('.csv', '');
        datasets[name] = subUrl + subHref;
      }
    }
  }
  return datasets;
}

const dataCache = new Map<string, DataRow[]>();

export async function loadData(url: string): Promise<DataRow[]> {
  if (dataCache.has(url)) return dataCache.get(url)!;

  return new Promise((resolve, reject) => {
    Papa.parse(url, {
      download: true,
      header: true,
      dynamicTyping: true,
      complete: (results) => {
        const data = results.data as DataRow[];
        const cleaned = data.filter(row => row.type != null && row.type !== '');
        dataCache.set(url, cleaned);
        resolve(cleaned);
      },
      error: reject
    });
  });
}

export function getGeneColumns(data: DataRow[]): string[] {
  if (!data.length) return [];
  return Object.keys(data[0]).filter(k => k !== 'sample_id' && k !== 'type' && k !== 'samples');
}

export function getNumericMatrix(data: DataRow[], columns: string[]): number[][] {
  return data.map(row => columns.map(col => Number(row[col]) || 0));
}

export function standardize(matrix: number[][]): number[][] {
  if (!matrix.length) return matrix;
  const nCols = matrix[0].length;
  const means = Array(nCols).fill(0);
  const stds = Array(nCols).fill(0);

  matrix.forEach(row => row.forEach((v, j) => { means[j] += v; }));
  means.forEach((_s, j) => { means[j] = means[j] / matrix.length; });

  matrix.forEach(row => row.forEach((v, j) => { stds[j] += (v - means[j]) ** 2; }));
  stds.forEach((_s, j) => { stds[j] = Math.sqrt(stds[j] / matrix.length) || 1; });

  return matrix.map(row => row.map((v, j) => (v - means[j]) / stds[j]));
}
