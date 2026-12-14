export default function MetricsTable({ title, rows = [], columns }) {
  const keys=columns||Object.keys(rows[0]||{})
  return <div className="table-block"><h3>{title}</h3><div className="table-scroll"><table><thead><tr>{keys.map(k=><th key={k}>{k.replaceAll('_',' ')}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{keys.map(k=><td key={k}>{format(r[k],k)}</td>)}</tr>)}</tbody></table>{!rows.length&&<p className="muted">No recorded results were found.</p>}</div></div>
}
function format(value,key){if(value===undefined||value===null)return '—';const n=Number(value);if(key?.startsWith('delta_')&&Number.isFinite(n))return `${n>0?'+':''}${(n*100).toFixed(2)} pp`;return Number.isFinite(n)&&String(value).includes('.')?(n<1&&n>0?`${(n*100).toFixed(2)}%`:n.toLocaleString(undefined,{maximumFractionDigits:3})):String(value)}
