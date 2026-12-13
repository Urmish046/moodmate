export const label = name => ({ enhanced_bilstm: 'Enhanced BiLSTM', bilstm: 'BiLSTM', face_proposed: 'Proposed Face CNN', mobilenetv2: 'MobileNetV2', densenet121: 'DenseNet121' }[name] || name)
export default function ModelSelector({ models, modality, selected, onChange }) {
  const available = models.filter(m => m.modality === modality && m.available)
  function change(name, checked) { if (checked && selected.length < 2) onChange([...selected, name]); else if (!checked) onChange(selected.filter(x => x !== name)) }
  return <div className="model-list">{available.map(m => <label className={`model-option ${selected.includes(m.name) ? 'chosen' : ''}`} key={m.name}><input type="checkbox" checked={selected.includes(m.name)} onChange={e => change(m.name, e.target.checked)} disabled={!selected.includes(m.name) && selected.length >= 2} /><span className="model-radio" /><span className="model-copy"><b>{label(m.name)}</b><small>{m.role === 'proposed' ? 'Proposed model' : 'Baseline model'}</small></span><span className={`role-pill ${m.role}`}>{m.role}</span></label>)}{!available.length && <p className="muted small">No models are currently available for this input.</p>}</div>
}
