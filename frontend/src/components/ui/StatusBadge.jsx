export default function StatusBadge({ children, variant = 'neutral' }) {
  return <span className={`badge badge-${variant}`}>{children}</span>
}
