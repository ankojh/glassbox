export function FormattedNumber({
  value,
  format,
  className,
}: {
  value: number;
  format: (value: number) => string;
  className?: string;
}) {
  return <span className={className}>{format(value)}</span>;
}
