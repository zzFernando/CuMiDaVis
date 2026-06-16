import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';
import { getNumericMatrix, standardize } from '../../utils/dataLoader';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const ParallelCoordinates: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const genes = selectedGenes.slice(0, 10);
      if (genes.length < 2) return;

      const width = 760;
      const height = 400;
      const margin = { top: 50, right: 60, bottom: 30, left: 60 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const matrix = standardize(getNumericMatrix(data, genes));
      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);
      const labels = data.map(d => d.type as string);

      const xScale = d3.scalePoint().domain(genes).range([0, innerW]);

      // Y scale per axis
      const yScales: Record<string, d3.ScaleLinear<number, number>> = {};
      genes.forEach((gene, gi) => {
        const vals = matrix.map(r => r[gi]);
        const ext = d3.extent(vals) as [number, number];
        yScales[gene] = d3.scaleLinear().domain([ext[0] - 0.2, ext[1] + 0.2]).range([innerH, 0]);
      });

      // Draw lines
      const line = (row: number[]) => {
        const pts: [number, number][] = genes.map(gene => {
          const gi = genes.indexOf(gene);
          return [xScale(gene)!, yScales[gene](row[gi])];
        });
        return d3.line()(pts);
      };

      g.selectAll('.sample-line')
        .data(matrix)
        .join('path')
        .attr('class', 'sample-line')
        .attr('d', (row) => line(row) || '')
        .attr('fill', 'none')
        .attr('stroke', (_, i) => color(labels[i]))
        .attr('stroke-width', 1)
        .attr('opacity', 0.3);

      // Draw axes with brushing
      const brushed = (event: d3.D3BrushEvent<unknown>, gene: string) => {
        if (!event.selection) {
          g.selectAll('.sample-line').attr('opacity', 0.3);
          return;
        }
        const [y0, y1] = event.selection as [number, number];
        const inBrush = (row: number[]) => {
          const gi = genes.indexOf(gene);
          const y = yScales[gene](row[gi]);
          return y >= y0 && y <= y1;
        };
        g.selectAll('.sample-line')
          .attr('opacity', (row: unknown) => inBrush(row as number[]) ? 0.8 : 0.05);
      };

      genes.forEach(gene => {
        const gAxis = g.append('g').attr('transform', `translate(${xScale(gene)},0)`);

        const brush = d3.brushY()
          .extent([[-8, 0], [8, innerH]])
          .on('brush end', (event) => brushed(event, gene));

        gAxis.append('g').call(d3.axisLeft(yScales[gene]).ticks(5))
          .selectAll('text').attr('fill', '#aaa').attr('font-size', '9px');

        gAxis.selectAll('.domain, .tick line').attr('stroke', '#555');

        gAxis.append('g').call(brush);

        gAxis.append('text')
          .attr('y', -10).attr('text-anchor', 'middle')
          .attr('fill', '#fafafa').attr('font-size', '10px')
          .text(gene.length > 10 ? gene.slice(0, 10) + '…' : gene);
      });

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Parallel Coordinates');

      // Legend
      const legend = svg.append('g').attr('transform', `translate(${margin.left},${height - margin.bottom + 5})`);
      types.slice(0, 8).forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(${i * 90},0)`);
        row.append('circle').attr('r', 5).attr('fill', color(type));
        row.append('text').attr('x', 9).attr('y', 4).attr('fill', '#aaa').attr('font-size', '10px').text(type.slice(0, 10));
      });
    } catch (e) {
      console.error('ParallelCoordinates error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
