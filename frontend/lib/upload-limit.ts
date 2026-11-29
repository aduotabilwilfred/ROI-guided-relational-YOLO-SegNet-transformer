const DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const configured = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_BYTES || DEFAULT_MAX_UPLOAD_BYTES);
export const MAX_UPLOAD_BYTES = Number.isInteger(configured) && configured > 0
  ? Math.min(configured, DEFAULT_MAX_UPLOAD_BYTES) : DEFAULT_MAX_UPLOAD_BYTES;
export const UPLOAD_LIMIT_LABEL = `${MAX_UPLOAD_BYTES / (1024 * 1024)} MiB`;
