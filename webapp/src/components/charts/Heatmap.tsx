import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';
import { getNumericMatrix, standardize } from '../../utils/dataLoader';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
  heatmapLimit: number;
}

export const Heatmap: React.FC<Props> = ({ data, selectedGenes, heatmapLimit }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const genes = selectedGenes.slice(0, heatmapLimit);
      if (genes.length < 2) return;

      const matrix = standardize(getNumericMatrix(data, genes));
      // Compute correlation matrix
      const n = genes.length;
      const corr: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          if (i === j) { corr[i][j] = 1; continue; }
          const xi = matrix.map(r => r[i]);
          const xj = matrix.map(r => r[j]);
          const meanI = xi.reduce((a, b) => a + b, 0) / xi.length;
          const meanJ = xj.reduce((a, b) => a + b, 0) / xj.length;
          let num = 0, denI = 0, denJ = 0;
          for (let k = 0; k < xi.length; k++) {
            num += (xi[k] - meanI) * (xj[k] - meanJ);
            denI += (xi[k] - meanI) ** 2;
            denJ += (xj[k] - meanJ) ** 2;
          }
          corr[i][j] = num / (Math.sqrt(denI * denJ) || 1);
        }
      }

      const cellSize = Math.max(8, Math.min(30, Math.floor(560 / n)));
      const labelSize = Math.min(80, cellSize * 3);
      const width = n * cellSize + labelSize + 60;
      const height = n * cellSize + labelSize + 60;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', Math.min(width, 900)).attr('height', Math.min(height, 700));

      const g = svg.append('g').attr('transform', `translate(${labelSize},${labelSize})`);

      const colorScale = d3.scaleSequential(d3.interpolateRdBu).domain([1, -1]);

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      // Cells
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          g.append('rect')
            .attr('x', j * cellSize).attr('y', i * cellSize)
            .attr('width', cellSize).attr('height', cellSize)
            .attr('fill', colorScale(corr[i][j]))
            .on('mouseover', (event) => {
              tooltip.style('opacity', 1)
                .html(`${genes[i]} × ${genes[j]}<br/>r = ${corr[i][j].toFixed(3)}`);
            })
            .on('mousemove', (event) => {
              tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
            })
            .on('mouseout', () => tooltip.style('opacity', 0));
        }
      }

      // Column labels
      if (cellSize >= 10) {
        g.selectAll('.col-label')
          .data(genes)
          .join('text')
          .attr('class', 'col-label')
          .attr('x', (_d, i) => i * cellSize + cellSize / 2)
          .attr('y', -4)
          .attr('text-anchor', 'end')
          .attr('transform', (_d, i) => `rotate(-45, ${i * cellSize + cellSize / 2}, -4)`)
          .attr('fill', '#aaa').attr('font-size', Math.max(7, cellSize * 0.4) + 'px')
          .text(d => d.length > 10 ? d.slice(0, 10) + '…' : d);

        g.selectAll('.row-label')
          .data(genes)
          .join('text')
          .attr('class', 'row-label')
          .attr('x', -4)
          .attr('y', (_d, i) => i * cellSize + cellSize / 2 + 4)
          .attr('text-anchor', 'end')
          .attr('fill', '#aaa').attr('font-size', Math.max(7, cellSize * 0.4) + 'px')
          .text(d => d.length > 10 ? d.slice(0, 10) + '…' : d);
      }

      // Color bar
      const defs = svg.append('defs');
      const gradient = defs.append('linearGradient').attr('id', 'heatmap-grad').attr('x1', '0%').attr('x2', '100%');
      gradient.append('stop').attr('offset', '0%').attr('stop-color', d3.interpolateRdBu(0));
      gradient.append('stop').attr('offset', '50%').attr('stop-color', d3.interpolateRdBu(0.5));
      gradient.append('stop').attr('offset', '100%').attr('stop-color', d3.interpolateRdBu(1));

      const barY = n * cellSize + 20;
      g.append('rect').attr('x', 0).attr('y', barY).attr('width', n * cellSize).attr('height', 10)
        .attr('fill', 'url(#heatmap-grad)');
      g.append('text').attr('x', 0).attr('y', barY + 24).attr('fill', '#aaa').attr('font-size', '10px').text('-1');
      g.append('text').attr('x', n * cellSize / 2).attr('y', barY + 24).attr('fill', '#aaa').attr('font-size', '10px').attr('text-anchor', 'middle').text('0');
      g.append('text').attr('x', n * cellSize).attr('y', barY + 24).attr('fill', '#aaa').attr('font-size', '10px').attr('text-anchor', 'end').text('1');

      svg.append('text').attr('x', labelSize + (n * cellSize) / 2).attr('y', 18).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Gene Correlation Heatmap');

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('Heatmap error:', e);
    }
  }, [data, selectedGenes, heatmapLimit]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto' }} />;
};
