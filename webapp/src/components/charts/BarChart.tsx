import React, { useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { DataRow } from '../../types';

interface Props {
  data: DataRow[];
  selectedGenes: string[];
}

export const BarChart: React.FC<Props> = ({ data, selectedGenes }) => {
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!svgRef.current || !data.length) return;
    try {
      // Use top 8 genes for readability
      const genes = selectedGenes.slice(0, 8);
      const types = [...new Set(data.map(d => d.type as string))].sort();

      // Compute mean expression per type per gene
      const meansByType: Record<string, Record<string, number>> = {};
      types.forEach(type => {
        meansByType[type] = {};
        const rows = data.filter(d => d.type === type);
        genes.forEach(gene => {
          const vals = rows.map(r => Number(r[gene]) || 0);
          meansByType[type][gene] = vals.reduce((a, b) => a + b, 0) / (vals.length || 1);
        });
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

      const x0 = d3.scaleBand().domain(genes).range([0, innerW]).padding(0.2);
      const x1 = d3.scaleBand().domain(types).range([0, x0.bandwidth()]).padding(0.05);

      const allVals = types.flatMap(t => genes.map(g2 => meansByType[t][g2]));
      const yMax = d3.max(allVals) || 1;
      const yScale = d3.scaleLinear().domain([0, yMax * 1.1]).range([innerH, 0]);

      const tooltip = d3.select('body').append('div')
        .attr('class', 'd3-tooltip')
        .style('position', 'absolute').style('background', '#1e2130').style('color', '#fafafa')
        .style('padding', '6px 10px').style('border-radius', '4px').style('font-size', '12px')
        .style('pointer-events', 'none').style('opacity', 0).style('border', '1px solid #4c78a8');

      genes.forEach(gene => {
        const gGene = g.append('g').attr('transform', `translate(${x0(gene)},0)`);
        types.forEach(type => {
          const val = meansByType[type][gene];
          gGene.append('rect')
            .attr('x', x1(type)!)
            .attr('y', yScale(val))
            .attr('width', x1.bandwidth())
            .attr('height', innerH - yScale(val))
            .attr('fill', color(type))
            .attr('opacity', 0.85)
            .on('mouseover', (event) => {
              tooltip.style('opacity', 1)
                .html(`${type}<br/>${gene}<br/>Mean: ${val.toFixed(4)}`);
            })
            .on('mousemove', (event) => {
              tooltip.style('left', `${event.pageX + 12}px`).style('top', `${event.pageY - 28}px`);
            })
            .on('mouseout', () => tooltip.style('opacity', 0));
        });
      });

      g.append('g').attr('transform', `translate(0,${innerH})`)
        .call(d3.axisBottom(x0))
        .selectAll('text').attr('fill', '#aaa').attr('transform', 'rotate(-25)').attr('text-anchor', 'end').attr('font-size', '10px');

      g.append('g').call(d3.axisLeft(yScale).ticks(6))
        .selectAll('text').attr('fill', '#aaa');

      svg.selectAll('.domain, .tick line').attr('stroke', '#555');

      g.append('text').attr('transform', 'rotate(-90)').attr('x', -innerH / 2).attr('y', -45)
        .attr('fill', '#fafafa').attr('text-anchor', 'middle').attr('font-size', '12px').text('Mean Expression');

      const legend = svg.append('g').attr('transform', `translate(${width - margin.right + 10},${margin.top})`);
      types.forEach((type, i) => {
        const row = legend.append('g').attr('transform', `translate(0,${i * 20})`);
        row.append('rect').attr('width', 12).attr('height', 12).attr('fill', color(type));
        row.append('text').attr('x', 16).attr('y', 10).attr('fill', '#fafafa').attr('font-size', '11px').text(type);
      });

      svg.append('text').attr('x', width / 2).attr('y', 22).attr('text-anchor', 'middle')
        .attr('fill', '#fafafa').attr('font-size', '14px').attr('font-weight', 'bold').text('Average Gene Expression by Type');

      return () => { tooltip.remove(); };
    } catch (e) {
      console.error('BarChart error:', e);
    }
  }, [data, selectedGenes]);

  if (!data.length) return <div className="chart-empty">No data available</div>;
  return <svg ref={svgRef} style={{ width: '100%', height: 'auto', maxWidth: 760 }} />;
};
