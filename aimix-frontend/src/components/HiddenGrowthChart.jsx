import React, { useRef, useImperativeHandle, forwardRef } from 'react';
import { Chart as ChartJS, LinearScale, PointElement, LineElement, LineController, ScatterController, Title, Tooltip, Legend } from 'chart.js';
import { Scatter } from 'react-chartjs-2';
import annotationPlugin from 'chartjs-plugin-annotation';

ChartJS.register(LinearScale, PointElement, LineElement, LineController, ScatterController, Title, Tooltip, Legend, annotationPlugin);

// Reference: INTERGROWTH-21st standard for Hadlock EFW (Stirnemann 2020), one row per day from 18+0 to 41+0 weeks:
// intergrowth21_hadlock_efw_standard.csv of the sv3.1 bundle, used as delivered. It replaces the v0.5 weekly table
// (22-40 weeks, a different standard: e.g. median at 22 weeks 525 g there vs 454 g here).
export const GROWTH_REFERENCE_NAME = 'INTERGROWTH-21st standard for Hadlock EFW';

const CENTILES = ['p3', 'p5', 'p10', 'p50', 'p90', 'p95', 'p97'];

/**
 * Parses the CSV (header: ga_days,ga_weeks,lambda,mu,sigma,p3_g,p5_g,p10_g,p50_g,p90_g,p95_g,p97_g) into rows
 * { ga_days, p3, p5, p10, p50, p90, p95, p97 } in grams, sorted by day. Columns are found by name, so their order
 * may change; rows with a missing or non-numeric value are skipped. Returns [] if the file is not that CSV.
 */
export function parseGrowthReferenceCsv(text) {
  const lines = String(text || '').trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const header = lines[0].split(',').map(h => h.trim());
  const col = (name) => header.indexOf(name);
  const dayCol = col('ga_days');
  const centileCols = CENTILES.map(k => col(`${k}_g`));
  if (dayCol < 0 || centileCols.some(i => i < 0)) {
    console.warn('Growth reference CSV: unexpected header', header);
    return [];
  }
  const rows = [];
  for (const line of lines.slice(1)) {
    const cells = line.split(',');
    const row = { ga_days: Number(cells[dayCol]) };
    CENTILES.forEach((k, j) => { row[k] = Number(cells[centileCols[j]]); });
    if ([row.ga_days, ...CENTILES.map(k => row[k])].every(Number.isFinite)) rows.push(row);
  }
  return rows.sort((a, b) => a.ga_days - b.ga_days);
}

const HiddenGrowthChart = forwardRef(({ patientData, referenceCurves }, ref) => {
  const chartRef = useRef(null);

  // 1. Allow the parent (ReportScreen) to request the chart as an image
  useImperativeHandle(ref, () => ({
    getBase64Image: () => {
      if (chartRef.current) {
        return chartRef.current.toBase64Image('image/png', 1.0);
      }
      return null;
    }
  }));

  // Rows from parseGrowthReferenceCsv (also accepts the old v0.5 JSON array, same keys)
  const rows = Array.isArray(referenceCurves) ? referenceCurves : referenceCurves?.rows;
  if (!patientData || !rows || rows.length === 0) return null;

  // 2. Reference curves: x = gestational age in weeks, y = EFW in grams
  const curve = (key) => rows.map(row => ({ x: row.ga_days / 7, y: row[key] }));

  // 3. The patient's point estimate
  const patientPoint = [{ x: patientData.ga_weeks, y: patientData.efw_grams }];

  // 4. 95% ranges (days -> weeks on the x axis). Results without intervals get no shaded area.
  const gaCi = Array.isArray(patientData.ga_ci95_days) ? patientData.ga_ci95_days : null;
  const efwCi = Array.isArray(patientData.efw_ci95_grams) ? patientData.efw_ci95_grams : null;

  const data = {
    datasets: [
      {
        type: 'line', label: '10th centile', data: curve('p10'),
        borderColor: '#9ca3af', borderWidth: 1.5, borderDash: [5, 5], pointRadius: 0, tension: 0   // daily points: no smoothing needed
      },
      {
        type: 'line', label: '50th centile', data: curve('p50'),
        borderColor: '#6b7280', borderWidth: 2, pointRadius: 0, tension: 0
      },
      {
        type: 'line', label: '90th centile', data: curve('p90'),
        borderColor: '#9ca3af', borderWidth: 1.5, borderDash: [5, 5], pointRadius: 0, tension: 0
      },
      {
        type: 'scatter',
        label: 'AI estimate',
        data: patientPoint,
        backgroundColor: '#ef4444',
        borderColor: '#ef4444',
        pointRadius: 8,
        pointStyle: 'crossRot',
        borderWidth: 3
      }
    ],
  };

  const annotations = (gaCi && efwCi) ? {
    uncertaintyRegion: {
      type: 'ellipse',
      drawTime: 'beforeDatasetsDraw',     // behind the red cross
      xMin: gaCi[0] / 7,
      xMax: gaCi[1] / 7,
      yMin: Math.max(0, efwCi[0]),        // never a negative weight
      yMax: efwCi[1],
      backgroundColor: 'rgba(59, 130, 246, 0.2)',
      borderWidth: 1,
      borderColor: 'rgba(59, 130, 246, 0.4)'
    }
  } : {};

  const options = {
    animation: false, // Critical: Disable animation so it renders instantly for PDF capture
    responsive: true,
    maintainAspectRatio: false,
    layout: { padding: 20 },
    scales: {
      x: {
        type: 'linear',
        min: 16, max: 42,               // the standard covers 18+0 to 41+0 weeks
        title: { display: true, text: 'Gestational age (weeks)', font: { size: 14 } }
      },
      y: {
        type: 'linear',
        min: 0, max: 4800,              // 97th centile at 41 weeks is ~4540 g
        title: { display: true, text: 'Estimated fetal weight (g)', font: { size: 14 } }
      }
    },
    plugins: {
      legend: { position: 'top', align: 'start' },
      title: { display: true, text: `Scan on the ${GROWTH_REFERENCE_NAME}`, font: { size: 16 } },
      annotation: { annotations }
    }
  };

  return (
    // Render off-screen with a fixed high-resolution size for crisp PDF printing
    <div style={{ position: 'absolute', top: '-9999px', left: '-9999px', width: '800px', height: '600px', backgroundColor: 'white' }}>
      <Scatter ref={chartRef} data={data} options={options} />
    </div>
  );
});

export default HiddenGrowthChart;
