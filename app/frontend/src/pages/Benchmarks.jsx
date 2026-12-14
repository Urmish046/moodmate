import { useEffect, useState } from 'react'
import { BarChart3, Database, Image as ImageIcon, Layers3 } from 'lucide-react'
import { getBenchmarks } from '../api'
import Alert from '../components/Alert'
import ChartGallery from '../components/ChartGallery'
import MetricsTable from '../components/MetricsTable'
import { label } from '../components/ModelSelector'

export default function Benchmarks({ models }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    getBenchmarks().then(setData).catch(e => setError(e.message))
  }, [])

  const inventory = new Map()
  Object.entries(data?.weights || {}).forEach(([manifestName, item]) => {
    const modelName = manifestName === 'proposed_face' ? 'face_proposed' : manifestName
    // Prefer the registry-shaped key if both legacy and registry names exist.
    if (!inventory.has(modelName) || manifestName === modelName) inventory.set(modelName, item)
  })
  const weights = [...inventory.entries()].map(([name, item]) => ({
    model: label(name),
    parameters: item.params,
    size_mb: item.size_mb,
    best_val_epoch: item.best_val_epoch,
    best_val_macro_f1: item.best_val_macro_f1,
    live: name !== 'roberta' && models.some(model => model.name === name && model.available)
      ? 'Available'
      : 'Benchmark only',
  }))
  const face = data?.proposed_face
    ? Object.entries(data.proposed_face)
      .filter(([, value]) => typeof value === 'number')
      .map(([metric, value]) => ({ metric, value }))
    : []
  const faceComparison = [
    data?.proposed_face && {
      model: 'Proposed Face CNN',
      accuracy: data.proposed_face.accuracy,
      precision_macro: data.proposed_face.precision_macro,
      recall_macro: data.proposed_face.recall_macro,
      f1_macro: data.proposed_face.f1_macro,
      precision_weighted: data.proposed_face.precision_weighted,
      recall_weighted: data.proposed_face.recall_weighted,
      f1_weighted: data.proposed_face.f1_weighted,
      roc_auc_macro_ovr: data.proposed_face.roc_auc_macro_ovr,
      pr_auc_macro: data.proposed_face.pr_auc_macro,
      params_m: data.proposed_face.params_m,
      latency_ms_per_sample: data.proposed_face.latency_ms_per_sample,
    },
    ...(data?.face_baselines || [])
      .filter(row => ['mobilenetv2', 'densenet121'].includes(row.model))
      .map(row => ({ model: label(row.model), ...row })),
  ].filter(Boolean)
    .sort((a, b) => Number(b.f1_macro || 0) - Number(a.f1_macro || 0))
    .map((row, index) => ({ rank: index === 0 ? 'Best macro F1' : '', ...row }))

  return (
    <main className="page-wrap benchmark-page">
      <section className="hero benchmark-hero">
        <div>
          <div className="hero-kicker"><span className="kicker-dot" /> Results you can inspect</div>
          <h1>Evidence, <em>in context.</em></h1>
          <p>Recorded evaluation results, ablation studies, and model artifacts from the experiments folder.</p>
        </div>
        <div className="benchmark-icon"><BarChart3 size={46} /><span>LAB 03 / 04</span></div>
      </section>

      {error && <Alert tone="error">{error}</Alert>}
      {!data && !error && <div className="notice">Loading recorded experiment results...</div>}

      {data && <>
        <div className="summary-strip">
          <div><Database /><span><b>{Object.keys(data.weights || {}).length}</b><small>checkpoint records</small></span></div>
          <div><Layers3 /><span><b>{data.text_ablation?.length || 0}</b><small>text ablation runs</small></span></div>
          <div><ImageIcon /><span><b>{data.images?.length || 0}</b><small>experiment figures</small></span></div>
        </div>

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">MODEL INVENTORY</span><h2>Saved model parameters</h2></div></div>
          <MetricsTable title="Manifest and best validation scores" rows={weights} />
          <p className="table-footnote">RoBERTa is a recorded benchmark and is not offered for live prediction.</p>
        </section>

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">LAB 03 - BASELINES</span><h2>Recorded comparisons</h2></div></div>
          <div className="two-tables">
            <MetricsTable title="Text baseline results" rows={data.text_baselines} />
            <MetricsTable title="Face baseline results" rows={data.face_baselines} />
          </div>
        </section>

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">FACE MODEL COMPARISON</span><h2>Proposed model vs face baselines</h2></div></div>
          <MetricsTable title="Recorded face test metrics" rows={faceComparison} />
        </section>

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">LAB 04 - PROPOSED TEXT MODEL</span><h2>Proposed model and baseline results</h2></div></div>
          <MetricsTable title="Recorded Lab 4 comparison" rows={data.text_master} />
        </section>

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">LAB 04 - ABLATION</span><h2>Text model component study</h2></div></div>
          <MetricsTable title="Recorded ablation metrics" rows={data.text_ablation} />
        </section>

        {face.length > 0 && <section className="panel benchmark-panel">
          <div className="section-heading">
            <div><span className="eyebrow">PROPOSED FACE MODEL</span><h2>Saved evaluation metrics</h2></div>
            <span className="step-badge">Source: best_model.json</span>
          </div>
          <MetricsTable title="Recorded test and validation metrics" rows={face} />
        </section>}

        <section className="panel benchmark-panel">
          <div className="section-heading"><div><span className="eyebrow">EXPERIMENT ARTIFACTS</span><h2>Charts &amp; evaluation figures</h2></div></div>
          <ChartGallery images={data.images} />
        </section>
      </>}
    </main>
  )
}
