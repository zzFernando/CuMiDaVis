import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { ScatterPoint } from '../../types';

interface Props {
  points: ScatterPoint[];
  loading: boolean;
}

export const UMAPPlot: React.FC<Props> = ({ points, loading }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !points.length) return;
    try {
      const width = 760;
      const height = 420;
      const margin = { top: 30, right: 160, bottom: 50, left: 60 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const labels = [...new Set(points.map(p => p.label))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(labels);

      const xExt = d3.extent(points, p => p.x) as [number, number];
      const yExt = d3.extent(points, p => p.y) as [number, number];
      const pad = 0.5;
      const xScale = d3.scaleLinear().domain([xExt[0] - pad, xExt[1] + pad]).range([0, innerW]);
      const yScale = d3.scaleLinear().domain([yExt[0] - pad, yExt[1] + pad]).range([innerH, 0]);

      g.append('g').attr('transform', `translate(0,${innerH})`).call(d3.axisBottom(xScale).ticks(6))
        .append('text').attr('x', innerW / 2).attr('y', 40).attr('fill', '#fafafa').attr('text-anchor', 'middle').text('UMAP 1');

      g.append('g').call(d3.axisLeft(yScale).ticks(6))
        .append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -45)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').text('UMAP 2');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');
      svg.selectAll('.tick text').attr('fill', '#aaa');

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      g.selectAll('circle')
        .data(points)
        .join('circle')
        .attr('cx', d => xScale(d.x))
        .attr('cy', d => yScale(d.y))
        .attr('r', 4)
        .attr('fill', d => color(d.label))
        .attr('opacity', 0.8)
        .on('mouseover', (event, d) => {
          tooltip.style('opacity', 1)
            .html(`<strong>${d.label}</strong><br/>UMAP1: ${d.x.toFixed(3)}<br/>UMAP2: ${d.y.toFixed(3)}`);
        })
        .on('mousemove', (event) => {
          tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
        })
        .on('mouseout', () => tooltip.style('opacity', 0));

      const legend = svg.append('g').attr('transform', `translate(${width - margin.right + 10},${margin.top})`);
      labels.forEach((label, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 20})`);
        row.append('circle').attr('r', 5).attr('fill', color(label));
        row.append('text').attr('x', 12).attr('y', 4).attr('fill', '#fafafa').attr('font-size', '11px').text(label);
      });

      svg.append('text').attr('x', width / 2).attr('y', 18).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('UMAP — 2 Components');

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('UMAPPlot error:', e);
    }
  }, [points]);

  if (loading) return <div className="chart-loading"><div className="spinner" /><span>Computing UMAP...</span></div>;
  if (!points.length) return <div className="chart-empty">No UMAP data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
