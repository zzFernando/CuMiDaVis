import React from 'react';
import { DataRow, ScatterPoint, AppParams } from '../types';
import { PCAPlot } from './charts/PCAPlot';
import { TSNEPlot } from './charts/TSNEPlot';
import { UMAPPlot } from './charts/UMAPPlot';
import { Heatmap } from './charts/Heatmap';
import { ViolinPlot } from './charts/ViolinPlot';
import { ScatterMatrix } from './charts/ScatterMatrix';
import { ParallelCoordinates } from './charts/ParallelCoordinates';
import { BarChart } from './charts/BarChart';
import { LineChart } from './charts/LineChart';
import { RegressionPlot } from './charts/RegressionPlot';
import { RadarChart } from './charts/RadarChart';
import { ClassDistribution } from './charts/ClassDistribution';
import { CorrelationScatter } from './charts/CorrelationScatter';

interface Props {
  data: DataRow[];
  params: AppParams;
  selectedGenes: string[];
  pcaPoints: ScatterPoint[];
  tsnePoints: ScatterPoint[];
  umapPoints: ScatterPoint[];
  tsneLoading: boolean;
  umapLoading: boolean;
  computingML: boolean;
  datasetName: string;
}

interface ChartCardProps {
  title: string;
  description: string;
  children: React.ReactNode;
}

const ChartCard: React.FC<ChartCardProps> = ({ title, description, children }) => (
  <div className="chart-card">
    <div className="chart-card-header">
      <h2 className="chart-title">{title}</h2>
      <p className="chart-desc">{description}</p>
    </div>
    <div className="chart-body">
      {children}
    </div>
  </div>
);

export const Dashboard: React.FC<Props> = ({
  data,
  params,
  selectedGenes,
  pcaPoints,
  tsnePoints,
  umapPoints,
  tsneLoading,
  umapLoading,
  computingML,
  datasetName,
}) => {
  if (!data.length) {
    return (
      <main className="dashboard dashboard-empty">
        <div className="welcome">
          <h1>CuMiDaVis</h1>
          <p>Select a cancer type and dataset from the sidebar to begin visualization.</p>
        </div>
      </main>
    );
  }

  return (
    <main className="dashboard">
      <div className="dashboard-header">
        <h1>Visualization Dashboard — {datasetName}</h1>
        {computingML && (
          <div className="ml-loading">
            <div className="spinner" />
            <span>Computing dimensionality reduction...</span>
          </div>
        )}
      </div>

      <div className="charts-grid">
        <ChartCard
          title="PCA — 2 Components"
          description="Principal Component Analysis reduces high-dimensional data into 2 components to reveal patterns and clusters."
        >
          <PCAPlot points={pcaPoints} />
        </ChartCard>

        <ChartCard
          title="t-SNE — 2 Components"
          description="t-SNE visualizes high-dimensional data in 2 dimensions, preserving local relationships."
        >
          <TSNEPlot points={tsnePoints} loading={tsneLoading} />
        </ChartCard>

        <ChartCard
          title="UMAP — 2 Components"
          description="UMAP reduces high-dimensional data to 2D, maintaining global structure and local clusters."
        >
          <UMAPPlot points={umapPoints} loading={umapLoading} />
        </ChartCard>

        <ChartCard
          title="Class Distribution"
          description="Frequency of each class (cancer subtype) in the dataset."
        >
          <ClassDistribution data={data} />
        </ChartCard>

        <ChartCard
          title="Correlation Heatmap"
          description="Correlation matrix between the selected genes. Blue = positive, red = negative correlation."
        >
          <Heatmap data={data} selectedGenes={selectedGenes} heatmapLimit={params.heatmapLimit} />
        </ChartCard>

        <ChartCard
          title="Violin Plot"
          description="Distribution of gene expression for a selected gene across different cancer subtypes."
        >
          <ViolinPlot data={data} selectedGene={params.selectedGeneForViolin} />
        </ChartCard>

        <ChartCard
          title="Scatter Matrix"
          description="Pairwise scatter plots between selected genes, colored by cancer subtype."
        >
          <ScatterMatrix data={data} selectedGenes={selectedGenes} scatterplotLimit={params.scatterplotLimit} />
        </ChartCard>

        <ChartCard
          title="Parallel Coordinates"
          description="Each line represents a sample. Brush on any axis to filter samples interactively."
        >
          <ParallelCoordinates data={data} selectedGenes={selectedGenes} />
        </ChartCard>

        <ChartCard
          title="Average Gene Expression"
          description="Mean expression per gene per cancer subtype (top 8 selected genes), grouped bars."
        >
          <BarChart data={data} selectedGenes={selectedGenes} />
        </ChartCard>

        <ChartCard
          title="Gene Expression Line Chart"
          description="Mean gene expression across selected genes, one line per cancer subtype."
        >
          <LineChart data={data} selectedGenes={selectedGenes} />
        </ChartCard>

        <ChartCard
          title="Regression Plot"
          description="Scatter of first two selected genes with OLS regression line per cancer subtype."
        >
          <RegressionPlot data={data} selectedGenes={selectedGenes} />
        </ChartCard>

        <ChartCard
          title="Radar Chart"
          description="Average gene expression for top genes per cancer subtype, displayed as a radar/spider chart."
        >
          <RadarChart data={data} selectedGenes={selectedGenes} />
        </ChartCard>

        <ChartCard
          title="Correlation Scatter"
          description="Scatter of two selected genes with marginal histograms, colored by cancer subtype."
        >
          <CorrelationScatter data={data} selectedGenes={selectedGenes} />
        </ChartCard>
      </div>
    </main>
  );
};
