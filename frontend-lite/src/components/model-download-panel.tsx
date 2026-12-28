import { Download, LoaderCircle, X } from "@/components/icons";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import type { ModelStatus } from "@/lib/use-model";

interface ModelDownloadPanelProps {
  status: ModelStatus | null;
  busy: boolean;
  onDownload: () => void;
  onCancel: () => void;
}

function formatSize(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) return "0 MB";
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

export function ModelDownloadPanel({
  status,
  busy,
  onDownload,
  onCancel,
}: ModelDownloadPanelProps) {
  const downloading = Boolean(status?.downloading);
  const percent = Math.max(0, Math.min(100, status?.percent ?? 0));
  const hasTotal = (status?.total_bytes ?? 0) > 0;
  const currentFile = status?.current_file?.split("/").pop() ?? null;

  return (
    <section className="space-y-5">
      <div className="relative overflow-hidden rounded-[1.75rem] border border-border-strong bg-surface-raised p-3 shadow-[var(--panel-shadow)] backdrop-blur-xl">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_18%_14%,var(--halo-a),transparent_22%),radial-gradient(circle_at_82%_18%,var(--halo-b),transparent_18%),linear-gradient(180deg,transparent,rgba(0,0,0,0.04))]" />
        <div className="relative flex min-h-[360px] flex-col items-center justify-center overflow-hidden rounded-[1.5rem] bg-surface-strong px-6 py-10 text-center backdrop-blur-md xl:min-h-[480px]">
          <span
            aria-hidden
            className="block h-24 w-24 bg-accent"
            style={{
              WebkitMaskImage: "url('/brand/bonsai-icon-horizontal-dark.svg')",
              maskImage: "url('/brand/bonsai-icon-horizontal-dark.svg')",
              WebkitMaskRepeat: "no-repeat",
              maskRepeat: "no-repeat",
              WebkitMaskSize: "contain",
              maskSize: "contain",
              WebkitMaskPosition: "center",
              maskPosition: "center",
            }}
          />
          <h2 className="mt-6 text-xl font-semibold tracking-tight text-foreground">
            Download the Bonsai model
          </h2>
          <p className="mt-2 max-w-[58ch] text-sm leading-6 text-muted-strong">
            The ternary checkpoint (<span className="font-mono text-xs">{status?.repo ?? "prism-ml/bonsai-image-ternary-4B-mlx-2bit"}</span>, about 3.9 GB) is fetched from Hugging Face on first use and stored locally. It is not bundled with the installer.
          </p>

          {status?.error ? (
            <Alert variant="destructive" className="mt-6 max-w-[560px] text-left">
              <AlertDescription>{status.error}</AlertDescription>
            </Alert>
          ) : null}

          {downloading ? (
            <div className="mt-7 w-full max-w-[520px] space-y-3">
              <div className="h-2 w-full overflow-hidden rounded-full bg-accent-soft">
                <div
                  className="h-full rounded-full bg-cta-bg transition-[width] duration-500"
                  style={{ width: `${hasTotal ? percent : 4}%` }}
                />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                <span className="inline-flex items-center gap-2 font-medium text-foreground">
                  <LoaderCircle className="size-3.5 animate-spin" />
                  {hasTotal ? `${percent.toFixed(1)}%` : "Preparing download…"}
                </span>
                <span>
                  {status?.total_bytes
                    ? `${formatSize(status.downloaded_bytes)} / ${formatSize(status.total_bytes)}`
                    : ""}
                  {status?.files_total
                    ? ` · file ${Math.min((status.files_done ?? 0) + 1, status.files_total)}/${status.files_total}`
                    : ""}
                </span>
              </div>
              <p className="truncate font-mono text-[11px] text-muted">
                {currentFile ?? "contacting huggingface.co"}
              </p>
              <Button size="sm" variant="outline" type="button" onClick={onCancel} disabled={busy}>
                <X className="size-3.5" />
                Cancel download
              </Button>
            </div>
          ) : (
            <div className="mt-7 flex flex-col items-center gap-3">
              <Button size="lg" type="button" onClick={onDownload} disabled={busy}>
                {busy ? <LoaderCircle className="size-4 animate-spin" /> : <Download className="size-4" />}
                {status?.error || status?.cancelled ? "Retry download" : "Download model"}
              </Button>
              <p className="text-xs text-muted">
                Resumable download. Renders stay disabled until the model is installed.
              </p>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
