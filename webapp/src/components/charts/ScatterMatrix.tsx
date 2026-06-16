import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';
import { getNumericMatrix, standardize } from '../../utils/dataLoader';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
  scatterplotLimit: number;
}

export const ScatterMatrix: React.FC<Props> = ({ data, selectedGenes, scatterplotLimit }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const genes = selectedGenes.slice(0, scatterplotLimit);
      const n = genes.length;
      if (n < 2) return;

      const cellSize = 150;
      const padding = 20;
      const labelSize = 60;
      const width = n * cellSize + labelSize;
      const height = n * cellSize + labelSize;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const matrix = standardize(getNumericMatrix(data, genes));
      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);
      const labels = data.map(d => d.type as string);

      // Build scales per gene
      const scales = genes.map((_, gi) => {
        const vals = matrix.map(r => r[gi]);
        const ext = d3.extent(vals) as [number, number];
        return d3.scaleLinear().domain([ext[0] - 0.5, ext[1] + 0.5]).range([padding, cellSize - padding]);
      });

      const g = svg.append('g').attr('transform', `translate(${labelSize},0)`);

      for (let row = 0; row < n; row++) {
        for (let col = 0; col < n; col++) {
          const cx = col * cellSize;
          const cy = row * cellSize;

          const cell = g.append('g').attr('transform', `translate(${cx},${cy})`);
          cell.append('rect').attr('width', cellSize).attr('height', cellSize)
            .attr('fill', '#16192a').attr('stroke', '#333');

          if (row === col) {
            // Diagonal: gene label
            cell.append('text')
              .attr('x', cellSize / 2).attr('y', cellSize / 2)
              .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
              .attr('fill', '#fafafa').attr('font-size', '11px').attr('font-weight', 'bold')
              .text(genes[row].length > 12 ? genes[row].slice(0, 12) + '…' : genes[row]);
          } else {
            const xS = scales[col];
            const yS = d3.scaleLinear()
              .domain(scales[row].domain())
              .range([cellSize - padding, padding]);

            cell.selectAll('circle')
              .data(matrix)
              .join('circle')
              .attr('cx', (d) => xS(d[col]))
              .attr('cy', (d) => yS(d[row]))
              .attr('r', 2.5)
              .attr('fill', (_, i) => color(labels[i]))
              .attr('opacity', 0.7);
          }
        }
      }

      // Gene labels on left
      genes.forEach((gene, i) => {
        svg.append('text')
          .attr('x', labelSize - 4)
          .attr('y', i * cellSize + cellSize / 2)
          .attr('text-anchor', 'end')
          .attr('dominant-baseline', 'middle')
          .attr('fill', '#aaa').attr('font-size', '10px')
          .text(gene.length > 10 ? gene.slice(0, 10) + '…' : gene);
      });

      svg.append('text').attr('x', (width) / 2).attr('y', height - 4).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '13px').attr('font-weight', 'bold').text('Scatter Matrix');
    } catch (e) {
      console.error('ScatterMatrix error:', e);
    }
  }, [data, selectedGenes, scatterplotLimit]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto' }} />;
};
