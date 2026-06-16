import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const RegressionPlot: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length || selectedGenes.length < 2) return;
    try {
      const geneX = selectedGenes[0];
      const geneY = selectedGenes[1];

      const width = 760;
      const height = 420;
      const margin = { top: 40, right: 160, bottom: 60, left: 60 };
      const innerW = width - margin.left - margin.right;
      const innerH = height - margin.top - margin.bottom;

      const svg = d3.select(svgRef.current);
      svg.selectAll('*').remove();
      svg.attr('width', width).attr('height', height);

      const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

      const types = [...new Set(data.map(d => d.type as string))].sort();
      const color = d3.scaleOrdinal(d3.schemeTableau10).domain(types);

      const xVals = data.map(d => Number(d[geneX]) || 0);
      const yVals = data.map(d => Number(d[geneY]) || 0);
      const xExt = d3.extent(xVals) as [number, number];
      const yExt = d3.extent(yVals) as [number, number];
      const xPad = (xExt[1] - xExt[0]) * 0.05 || 0.5;
      const yPad = (yExt[1] - yExt[0]) * 0.05 || 0.5;

      const xScale = d3.scaleLinear().domain([xExt[0] - xPad, xExt[1] + xPad]).range([0, innerW]);
      const yScale = d3.scaleLinear().domain([yExt[0] - yPad, yExt[1] + yPad]).range([innerH, 0]);

      // OLS per type
      function ols(xs: number[], ys: number[]) {
        const n = xs.length;
        if (n < 2) return null;
        const mx = d3.mean(xs)!;
        const my = d3.mean(ys)!;
        let num = 0, den = 0;
        xs.forEach((x, i) => { num += (x - mx) * (ys[i] - my); den += (x - mx) ** 2; });
        const slope = den ? num / den : 0;
        const intercept = my - slope * mx;
        return { slope, intercept };
      }

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      // Scatter points
      g.selectAll('circle')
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

      // Regression lines per type
      types.forEach(type => {
        const typeData = data.filter(d => d.type === type);
        const xs = typeData.map(d => Number(d[geneX]) || 0);
        const ys = typeData.map(d => Number(d[geneY]) || 0);
        const reg = ols(xs, ys);
        if (!reg) return;

        const [x0, x1] = xScale.domain();
        const y0 = reg.slope * x0 + reg.intercept;
        const y1 = reg.slope * x1 + reg.intercept;

        g.append('line')
          .attr('x1', xScale(x0)).attr('y1', yScale(y0))
          .attr('x2', xScale(x1)).attr('y2', yScale(y1))
          .attr('stroke', color(type)).attr('stroke-width', 2).attr('stroke-dasharray', '6,3').attr('opacity', 0.9);
      });

      g.append('g').attr('transform', `translate(0,${innerH})`).call(d3.axisBottom(xScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');
      g.append('g').call(d3.axisLeft(yScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      g.append('text').attr('x', innerW / 2).attr('y', innerH + 45)
        .attr('text-anchor', 'middle').attr('fill', '#fafafa').attr('font-size', '12px').text(geneX);
      g.append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -45)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').attr('font-size', '12px').text(geneY);

      const legend = svg.append('g').attr('transform', `translate(${width - margin.right + 10},${margin.top})`);
      types.forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 20})`);
        row.append('circle').attr('r', 5).attr('fill', color(type));
        row.append('text').attr('x', 12).attr('y', 4).attr('fill', '#fafafa').attr('font-size', '11px').text(type);
      });

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold')
        .text(`Regression: ${geneX} vs ${geneY}`);

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('RegressionPlot error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
