import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const CorrelationScatter: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length || selectedGenes.length < 2) return;
    try {
      const geneX = selectedGenes[0];
      const geneY = selectedGenes[1];

      const margin = { top: 20, right: 80, bottom: 80, left: 80 };
      const scatter = { w: 520, h: 400 };
      const hist = 80;
      const width = margin.left + scatter.w + hist + margin.right;
      const height = margin.top + hist + scatter.h + margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      const xVals = data.map(d => Number(d[geneX]) || 0);
      const yVals = data.map(d => Number(d[geneY]) || 0);
      const xExt = d3.extent(xVals) as [number, number];
      const yExt = d3.extent(yVals) as [number, number];
      const xPad = (xExt[1] - xExt[0]) * 0.05 || 0.5;
      const yPad = (yExt[1] - yExt[0]) * 0.05 || 0.5;

      const xScale = d3.scaleLinear().domain([xExt[0] - xPad, xExt[1] + xPad]).range([0, scatter.w]);
      const yScale = d3.scaleLinear().domain([yExt[0] - yPad, yExt[1] + yPad]).range([scatter.h, 0]);

      // Main scatter
      const gScatter = svg.append('g').attr('transform', `translate(${margin.left},${margin.top + hist})`);

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      gScatter.selectAll('circle')
        .data(data)
        .join('circle')
        .attr('cx', d => xScale(Number(d[geneX]) || 0))
        .attr('cy', d => yScale(Number(d[geneY]) || 0))
        .attr('r', 4)
        .attr('fill', d => color(d.type as string))
        .attr('opacity', 0.7)
        .on('mouseover', (event, d) => {
          tooltip.style('opacity', 1)
            .html(`${d.type}<br/>${geneX}: ${Number(d[geneX]).toFixed(4)}<br/>${geneY}: ${Number(d[geneY]).toFixed(4)}`);
        })
        .on('mousemove', (event) => {
          tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
        })
        .on('mouseout', () => tooltip.style('opacity', 0));

      gScatter.append('g').attr('transform', `translate(0,${scatter.h})`).call(d3.axisBottom(xScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');
      gScatter.append('g').call(d3.axisLeft(yScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      gScatter.append('text').attr('x', scatter.w / 2).attr('y', scatter.h + 45)
        .attr('text-anchor', 'middle').attr('fill', '#fafafa').attr('font-size', '12px').text(geneX);
      gScatter.append('text').attr('transform', 'rotate(-90)').attr('x', -scatter.h / 2).attr('y', -55)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').attr('font-size', '12px').text(geneY);

      // Top histogram (X)
      const nBins = 20;
      const xHistScale = d3.scaleLinear().domain(xScale.domain()).range([0, scatter.w]);
      const xBins = d3.bin().domain(xScale.domain() as [number, number]).thresholds(nBins)(xVals);
      const xHistYScale = d3.scaleLinear().domain([0, d3.max(xBins, b => b.length)!]).range([hist, 0]);

      const gTopHist = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);
      gTopHist.selectAll('rect')
        .data(xBins)
        .join('rect')
        .attr('x', d => xHistScale(d.x0!))
        .attr('y', d => xHistYScale(d.length))
        .attr('width', d => Math.max(0, xHistScale(d.x1!) - xHistScale(d.x0!) - 1))
        .attr('height', d => hist - xHistYScale(d.length))
        .attr('fill', '#4c78a8').attr('opacity', 0.7);

      // Right histogram (Y)
      const yHistScale = d3.scaleLinear().domain(yScale.domain()).range([scatter.h, 0]);
      const yBins = d3.bin().domain(yScale.domain() as [number, number]).thresholds(nBins)(yVals);
      const yHistXScale = d3.scaleLinear().domain([0, d3.max(yBins, b => b.length)!]).range([0, hist]);

      const gRightHist = svg.append('g').attr('transform', `translate(${margin.left + scatter.w},${margin.top + hist})`);
      gRightHist.selectAll('rect')
        .data(yBins)
        .join('rect')
        .attr('y', d => yHistScale(d.x1!))
        .attr('x', 0)
        .attr('height', d => Math.max(0, yHistScale(d.x0!) - yHistScale(d.x1!) - 1))
        .attr('width', d => yHistXScale(d.length))
        .attr('fill', '#4c78a8').attr('opacity', 0.7);

      // Legend
      const legend = svg.append('g').attr('transform', `translate(${margin.left + scatter.w + hist + 5},${margin.top + hist})`);
      types.forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 18})`);
        row.append('circle').attr('r', 5).attr('fill', color(type));
        row.append('text').attr('x', 10).attr('y', 4).attr('fill', '#fafafa').attr('font-size', '10px').text(type);
      });

      svg.append('text').attr('x', margin.left + scatter.w / 2).attr('y', 14).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold')
        .text(`Correlation Scatter: ${geneX} vs ${geneY}`);

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('CorrelationScatter error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto' }} />;
};
