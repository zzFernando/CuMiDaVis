import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const RadarChart: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const genes = selectedGenes.slice(0, 10);
      if (genes.length < 3) return;

      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      // Mean per type per gene
      const meansByType: Record<string, number[]> = {};
      types.forEach(type => {
        const rows = data.filter(d => d.type === type);
        meansByType[type] = genes.map(gene =>
          rows.map(r => Number(r[gene]) || 0).reduce((a, b) => a + b, 0) / (rows.length || 1)
        );
      });

      const width = 500;
      const height = 500;
      const cx = width / 2;
      const cy = height / 2;
      const radius = Math.min(cx, cy) - 80;
      const nAxes = genes.length;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${cx},${cy})`);

      // All values for scale
      const allVals = Object.values(meansByType).flat();
      const maxVal = d3.max(allVals) || 1;
      const rScale = d3.scaleLinear().domain([0, maxVal]).range([0, radius]);

      const angleSlice = (2 * Math.PI) / nAxes;

      // Grid circles
      [0.2, 0.4, 0.6, 0.8, 1].forEach(pct => {
        g.append('circle').attr('r', radius * pct).attr('fill', 'none').attr('stroke', '#444').attr('stroke-dasharray', '3,3');
        g.append('text').attr('x', 4).attr('y', -radius * pct + 4).attr('fill', '#555').attr('font-size', '9px')
          .text((maxVal * pct).toFixed(2));
      });

      // Axes
      genes.forEach((gene, i) => {
        const angle = angleSlice * i - Math.PI / 2;
        const x = radius * Math.cos(angle);
        const y = radius * Math.sin(angle);
        g.append('line').attr('x1', 0).attr('y1', 0).attr('x2', x).attr('y2', y)
          .attr('stroke', '#555').attr('stroke-width', 1);

        const lx = (radius + 20) * Math.cos(angle);
        const ly = (radius + 20) * Math.sin(angle);
        g.append('text').attr('x', lx).attr('y', ly)
          .attr('text-anchor', Math.abs(Math.cos(angle)) < 0.1 ? 'middle' : Math.cos(angle) > 0 ? 'start' : 'end')
          .attr('dominant-baseline', Math.abs(Math.sin(angle)) < 0.1 ? 'middle' : Math.sin(angle) > 0 ? 'hanging' : 'auto')
          .attr('fill', '#aaa').attr('font-size', '10px')
          .text(gene.length > 10 ? gene.slice(0, 10) + '…' : gene);
      });

      // Radar paths
      types.forEach(type => {
        const vals = meansByType[type];
        const points = vals.map((v, i) => {
          const angle = angleSlice * i - Math.PI / 2;
          const r = rScale(v);
          return [r * Math.cos(angle), r * Math.sin(angle)] as [number, number];
        });
        points.push(points[0]); // close the path

        g.append('path')
          .datum(points)
          .attr('d', d3.line()(points)!)
          .attr('fill', color(type))
          .attr('fill-opacity', 0.15)
          .attr('stroke', color(type))
          .attr('stroke-width', 2);
      });

      // Legend
      const legend = svg.append('g').attr('transform', `translate(10,10)`);
      types.forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 18})`);
        row.append('rect').attr('width', 10).attr('height', 10).attr('fill', color(type)).attr('opacity', 0.8);
        row.append('text').attr('x', 14).attr('y', 9).attr('fill', '#fafafa').attr('font-size', '10px').text(type);
      });

      svg.append('text').attr('x', cx).attr('y', 16).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Radar Chart — Gene Expression');
    } catch (e) {
      console.error('RadarChart error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 500 }} />;
};
