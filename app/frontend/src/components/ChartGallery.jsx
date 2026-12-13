const priority=['lab4_text_ablation_macro_f1.png','lab4_text_ablation_delta.png','lab4_text_confusion_matrix.png','lab4_text_roc.png','compare_acc_f1.png','compare_params_vs_latency.png','compare_per_class_f1.png','proposed_face_architecture.png']
export default function ChartGallery({ images=[] }) {
 const ordered=[...priority.filter(x=>images.includes(x)),...images.filter(x=>!priority.includes(x))]
 const title=name=>name.replace(/\.png$/,'').replaceAll('_',' ')
 return <div className="chart-grid">{ordered.map(name=><figure className="chart-card" key={name}><img src={`/api/benchmarks/images/${encodeURIComponent(name)}`} alt={title(name)}/><figcaption>{title(name)}</figcaption></figure>)}{!ordered.length&&<p className="muted">No experiment charts were found.</p>}</div>
}
