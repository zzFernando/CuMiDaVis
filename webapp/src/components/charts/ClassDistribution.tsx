import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
}

export const ClassDistribution: React.FC<Props> = ({ data }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      const counts: Record<string, number> = {};
      data.forEach(row => {
        const t = row.type as string;
        counts[t] = (counts[t] || 0) + 1;
      });
      const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);

      const width = 600;
      const height = 60 + sorted.length * 32;
      const margin = { top: 40, right: 60, bottom: 20, left: 180 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const types = sorted.map(d => d[0]);
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      const yScale = d3.scaleBand().domain(types).range([0, innerH]).padding(0.25);
      const xScale = d3.scaleLinear().domain([0, d3.max(sorted, d => d[1])! * 1.1]).range([0, innerW]);

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      g.selectAll('rect')
        .data(sorted)
        .join('rect')
        .attr('y', d => yScale(d[0])!)
        .attr('width', d => xScale(d[1]))
        .attr('height', yScale.bandwidth())
        .attr('fill', d => color(d[0]))
        .attr('opacity', 0.85)
        .on('mouseover', (event, d) => {
          tooltip.style('opacity', 1).html(`<strong>${d[0]}</strong><br/>Count: ${d[1]}`);
        })
        .on('mousemove', (event) => {
          tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
        })
        .on('mouseout', () => tooltip.style('opacity', 0));

      // Count labels
      g.selectAll('.count-label')
        .data(sorted)
        .join('text')
        .attr('class', 'count-label')
        .attr('x', d => xScale(d[1]) + 5)
        .attr('y', d => yScale(d[0])! + yScale.bandwidth() / 2 + 4)
        .attr('fill', '#fafafa').attr('font-size', '11px')
        .text(d => d[1]);

      g.append('g').call(d3.axisLeft(yScale)).selectAll('text').attr('fill', '#fafafa').attr('font-size', '12px');
      g.append('g').attr('transform', `translate(0,${innerH})`).call(d3.axisBottom(xScale).ticks(5))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Class Distribution');

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('ClassDistribution error:', e);
    }
  }, [data]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto' }} />;
};
