import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGene: string;
}

export const ViolinPlot: React.FC<Props> = ({ data, selectedGene }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length || !selectedGene) return;
    try {
      const width = 760;
      const height = 420;
      const margin = { top: 40, right: 40, bottom: 70, left: 60 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      const values = data.map(d => Number(d[selectedGene]) || 0);
      const xScale = d3.scaleBand().domain(types).range([0, innerW]).padding(0.2);
      const yScale = d3.scaleLinear().domain([d3.min(values)! - 0.5, d3.max(values)! + 0.5]).range([innerH, 0]);

      g.append('g').attr('transform', `translate(0,${innerH})`).call(d3.axisBottom(xScale))
        .selectAll('text').attr('fill', '#aaa').attr('transform', 'rotate(-20)').attr('text-anchor', 'end');

      g.append('g').call(d3.axisLeft(yScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      // KDE function
      function kernelDensityEstimator(kernel: (v: number) => number, X: number[]) {
        return function(V: number[]) {
          return X.map(x => [x, d3.mean(V, v => kernel(x - v))!] as [number, number]);
        };
      }
      function epanechnikov(bandwidth: number) {
        return (v: number) => Math.abs(v /= bandwidth) <= 1 ? 0.75 * (1 - v * v) / bandwidth : 0;
      }

      const yValues = d3.range(yScale.domain()[0], yScale.domain()[1], (yScale.domain()[1] - yScale.domain()[0]) / 100);
      const bandwidth = (yScale.domain()[1] - yScale.domain()[0]) / 8;
      const kde = kernelDensityEstimator(epanechnikov(bandwidth), yValues);

      types.forEach(type => {
        const typeValues = data.filter(d => d.type === type).map(d => Number(d[selectedGene]) || 0);
        if (!typeValues.length) return;
        const density = kde(typeValues);
        const maxDensity = d3.max(density, d => d[1])!;
        const halfWidth = (xScale.bandwidth() / 2) * 0.9;
        const widthScale = d3.scaleLinear().domain([0, maxDensity]).range([0, halfWidth]);

        const xMid = xScale(type)! + xScale.bandwidth() / 2;

        const area = d3.area<[number, number]>()
          .x0(d => xMid - widthScale(d[1]))
          .x1(d => xMid + widthScale(d[1]))
          .y(d => yScale(d[0]))
          .curve(d3.curveCatmullRom);

        g.append('path')
          .datum(density)
          .attr('d', area)
          .attr('fill', color(type))
          .attr('opacity', 0.7)
          .attr('stroke', color(type))
          .attr('stroke-width', 1);

        // Box
        const q1 = d3.quantile(typeValues.sort(d3.ascending), 0.25)!;
        const median = d3.quantile(typeValues, 0.5)!;
        const q3 = d3.quantile(typeValues, 0.75)!;

        g.append('rect')
          .attr('x', xMid - 6).attr('y', yScale(q3))
          .attr('width', 12).attr('height', yScale(q1) - yScale(q3))
          .attr('fill', '#333').attr('stroke', '#fafafa').attr('stroke-width', 1.5);

        g.append('line')
          .attr('x1', xMid - 6).attr('x2', xMid + 6)
          .attr('y1', yScale(median)).attr('y2', yScale(median))
          .attr('stroke', '#fafafa').attr('stroke-width', 2);
      });

      // Y axis label
      g.append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -45)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').attr('font-size', '12px').text('Gene Expression');

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold')
        .text(`Violin Plot — ${selectedGene}`);
    } catch (e) {
      console.error('ViolinPlot error:', e);
    }
  }, [data, selectedGene]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
