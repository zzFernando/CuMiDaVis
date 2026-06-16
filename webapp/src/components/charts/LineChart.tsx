import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const LineChart: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const genes = selectedGenes.slice(0, 10);
      const types = [...new Set(data.map(d => d.type as string))].sort();

      // Mean expression per type per gene
      const series: Array<{ type: string; values: Array<{ gene: string; mean: number }> }> = types.map(type => {
        const rows = data.filter(d => d.type === type);
        return {
          type,
          values: genes.map(gene => ({
            gene,
            mean: rows.map(r => Number(r[gene]) || 0).reduce((a, b) => a + b, 0) / (rows.length || 1)
          }))
        };
      });

      const width = 760;
      const height = 420;
      const margin = { top: 40, right: 160, bottom: 80, left: 60 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      const xScale = d3.scalePoint().domain(genes).range([0, innerW]).padding(0.1);
      const allMeans = series.flatMap(s => s.values.map(v => v.mean));
      const yScale = d3.scaleLinear().domain([d3.min(allMeans)! - 0.1, d3.max(allMeans)! + 0.1]).range([innerH, 0]);

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      const lineGen = d3.line<{ gene: string; mean: number }>()
        .x(d => xScale(d.gene)!)
        .y(d => yScale(d.mean))
        .curve(d3.curveMonotoneX);

      series.forEach(s => {
        g.append('path')
          .datum(s.values)
          .attr('fill', 'none')
          .attr('stroke', color(s.type))
          .attr('stroke-width', 2)
          .attr('d', lineGen);

        g.selectAll(`.dot-${s.type.replace(/\s+/g, '_')}`)
          .data(s.values)
          .join('circle')
          .attr('cx', d => xScale(d.gene)!)
          .attr('cy', d => yScale(d.mean))
          .attr('r', 4)
          .attr('fill', color(s.type))
          .on('mouseover', (event, d) => {
            tooltip.style('opacity', 1)
              .html(`${s.type}<br/>${d.gene}<br/>Mean: ${d.mean.toFixed(4)}`);
          })
          .on('mousemove', (event) => {
            tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
          })
          .on('mouseout', () => tooltip.style('opacity', 0));
      });

      g.append('g').attr('transform', `translate(0,${innerH})`)
        .call(d3.axisBottom(xScale))
        .selectAll('text').attr('fill', '#aaa').attr('transform', 'rotate(-25)').attr('text-anchor', 'end').attr('font-size', '10px');

      g.append('g').call(d3.axisLeft(yScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      g.append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -45)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').attr('font-size', '12px').text('Mean Expression');

      const legend = svg.append('g').attr('transform', `translate(${width - margin.right + 10},${margin.top})`);
      types.forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 20})`);
        row.append('line').attr('x1', 0).attr('x2', 16).attr('y1', 6).attr('y2', 6)
          .attr('stroke', color(type)).attr('stroke-width', 2);
        row.append('text').attr('x', 20).attr('y', 10).attr('fill', '#fafafa').attr('font-size', '11px').text(type);
      });

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Mean Gene Expression Line Chart');

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('LineChart error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
