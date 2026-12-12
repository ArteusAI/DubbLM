import React, { useState, useEffect } from 'react';
import {
  Sparkles,
  X,
  Download,
  FileText,
  Loader2,
  AlertCircle,
  CheckCircle,
  Copy,
  Check,
  RotateCcw,
  XCircle,
  Film,
  Archive,
  Monitor,
  Smartphone,
  Maximize,
} from 'lucide-react';
import api, {
  NarrativeClipFormat,
  NarrativeClipJobResponse,
  GenerateNarrativeClipsRequest,
} from '../api';
import { DEFAULT_NARRATIVE_CLIPS_MODEL } from '../constants';

interface NarrativeClipsModalProps {
  projectId: string;
  isOpen: boolean;
  onClose: () => void;
  job: NarrativeClipJobResponse | null;
  defaultModel: string;
  defaultBrandUrl: string;
  defaultBrandName: string;
  sourceWidth?: number | null;
  sourceHeight?: number | null;
  onJobUpdated: (job: NarrativeClipJobResponse | null) => void;
}

const PHASE_LABELS: Record<string, string> = {
  preparing: 'Загружаю видео и транскрипт из артефактов…',
  planning: 'Ищу нарративные истории и строю сценарий…',
  aligning: 'Уточняю тайминги и паузы выбранных фрагментов…',
  rendering_clips: 'Рендерю нарративные срезки…',
  rendering_hook: 'Собираю хук-ролик…',
  packaging: 'Упаковываю файлы и архив…',
  done: 'Готово',
  failed: 'Ошибка генерации',
  cancelled: 'Отменено',
};

const FORMAT_LABELS: Record<NarrativeClipFormat, string> = {
  original: 'Оригинальный',
  horizontal: '16:9',
  vertical: '9:16',
};

const formatDuration = (sec: number): string => {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, '0')}`;
};

const formatBytes = (bytes?: number): string => {
  if (!bytes || bytes <= 0) return '0 Б';
  const units = ['Б', 'КБ', 'МБ', 'ГБ'];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const v = bytes / 1024 ** idx;
  return `${v >= 10 || idx === 0 ? Math.round(v) : v.toFixed(1)} ${units[idx]}`;
};

export const NarrativeClipsModal: React.FC<NarrativeClipsModalProps> = ({
  projectId,
  isOpen,
  onClose,
  job,
  defaultModel,
  defaultBrandUrl,
  defaultBrandName,
  sourceWidth,
  sourceHeight,
  onJobUpdated,
}) => {
  const [format, setFormat] = useState<NarrativeClipFormat>('original');
  const [clipCount, setClipCount] = useState<number>(3);
  const [includeHook, setIncludeHook] = useState<boolean>(true);
  const [model, setModel] = useState<string>(defaultModel || DEFAULT_NARRATIVE_CLIPS_MODEL);
  const [focus, setFocus] = useState<string>('');
  const [branding, setBranding] = useState<boolean>(true);
  const [brandUrl, setBrandUrl] = useState<string>(defaultBrandUrl || 'ai-borsch.ru');

  const [showForm, setShowForm] = useState<boolean>(false);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (defaultModel) setModel((prev) => prev || defaultModel);
  }, [defaultModel]);

  useEffect(() => {
    if (defaultBrandUrl) setBrandUrl(defaultBrandUrl);
  }, [defaultBrandUrl]);

  // Reset form-override toggle when modal opens or active job appears
  useEffect(() => {
    if (!isOpen) return;
    if (job && (job.status === 'queued' || job.status === 'running')) {
      setShowForm(false);
    } else if (job && job.status === 'completed' && job.result) {
      setShowForm(false);
    } else {
      setShowForm(true);
    }
    setSubmitError(null);
  }, [isOpen, job?.jobId, job?.status]);

  if (!isOpen) return null;

  const isRunning = job?.status === 'queued' || job?.status === 'running';
  const isCompleted = job?.status === 'completed' && Boolean(job.result);
  const isFailed = job?.status === 'failed';

  const sourceOrientationHint = (() => {
    if (!sourceWidth || !sourceHeight) return 'как у видео';
    if (sourceHeight > sourceWidth) return `9:16 (${sourceWidth}×${sourceHeight})`;
    return `16:9 (${sourceWidth}×${sourceHeight})`;
  })();

  const handleCopy = async (id: string, text: string) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleStart = async (event: React.FormEvent) => {
    event.preventDefault();
    if (submitting || isRunning) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const payload: GenerateNarrativeClipsRequest = {
        clipCount,
        includeHook,
        format,
        model: model.trim() || defaultModel || DEFAULT_NARRATIVE_CLIPS_MODEL,
        focus: focus.trim(),
        branding,
        brandName: defaultBrandName || 'ИИ Борщ',
        brandUrl: brandUrl.trim(),
      };
      const created = await api.generateNarrativeClips(projectId, payload);
      onJobUpdated(created);
      setShowForm(false);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Не удалось запустить генерацию клипов');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!job || cancelling) return;
    setCancelling(true);
    try {
      await api.cancelNarrativeClipsJob(projectId, job.jobId);
      onJobUpdated(null);
      setShowForm(true);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Не удалось отменить задачу');
    } finally {
      setCancelling(false);
    }
  };

  const result = job?.result;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600/15 ring-1 ring-brand-500/40">
              <Sparkles className="h-5 w-5 text-brand-400" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">AI-клипы и хук-ролик</h3>
              <p className="text-xs text-zinc-400">
                Поиск нарративных историй, субтитры по финальному аудио и сборка хук-трейлера
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-zinc-900 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-white"
            aria-label="Закрыть"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5">
          {/* Active Job Progress */}
          {isRunning && job && (
            <div className="space-y-5 py-4">
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5">
                <div className="flex items-center gap-3">
                  <Loader2 className="h-5 w-5 shrink-0 animate-spin text-brand-400" />
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-semibold text-white">
                      {PHASE_LABELS[job.phase] || 'Генерирую клипы…'}
                    </div>
                    {job.message && (
                      <div className="mt-0.5 truncate text-xs text-zinc-400">{job.message}</div>
                    )}
                  </div>
                  <span className="shrink-0 text-sm font-bold text-brand-400">
                    {Math.round(job.progress || 0)}%
                  </span>
                </div>
                <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-brand-500 transition-all duration-300"
                    style={{ width: `${Math.min(100, Math.max(2, job.progress || 0))}%` }}
                  />
                </div>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-500">
                  <span>
                    Формат:{' '}
                    <strong className="text-zinc-300">
                      {FORMAT_LABELS[(job.options?.format as NarrativeClipFormat) || 'original'] || 'Оригинальный'}
                    </strong>
                    {' · '}Модель:{' '}
                    <strong className="text-zinc-300">
                      {String(job.options?.model || defaultModel)}
                    </strong>
                  </span>
                  <span>Можно закрыть окно или обновить страницу — генерация продолжится</span>
                </div>
              </div>
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={handleCancel}
                  disabled={cancelling}
                  className="inline-flex items-center gap-2 rounded-lg border border-zinc-700 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-300 transition-colors hover:bg-zinc-800 hover:text-white disabled:opacity-50"
                >
                  {cancelling ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <XCircle className="h-3.5 w-3.5" />}
                  Отменить генерацию
                </button>
              </div>
            </div>
          )}

          {/* Completed Results */}
          {!isRunning && isCompleted && result && !showForm && job && (
            <div className="space-y-6">
              {/* Summary & Action Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/25 bg-emerald-500/5 px-4 py-3">
                <div className="flex items-center gap-2.5 text-sm">
                  <CheckCircle className="h-5 w-5 shrink-0 text-emerald-400" />
                  <div>
                    <span className="font-semibold text-white">
                      Готово: {result.clips.length} {result.clips.length === 1 ? 'срезка' : result.clips.length < 5 ? 'срезки' : 'срезок'}
                      {result.hook ? ' + хук-ролик' : ''}
                    </span>
                    <span className="ml-2 text-xs text-zinc-400">
                      {FORMAT_LABELS[result.format]} · {result.resolvedWidth}×{result.resolvedHeight} · {result.model}
                    </span>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {result.zipFilename && (
                    <a
                      href={api.getNarrativeClipFileUrl(projectId, job.jobId, result.zipFilename, true)}
                      download={result.zipFilename}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-2 text-xs font-bold text-white transition-colors hover:bg-brand-500"
                    >
                      <Archive className="h-3.5 w-3.5" />
                      Скачать всё ({formatBytes(result.zipSize)})
                    </a>
                  )}
                  <button
                    type="button"
                    onClick={() => setShowForm(true)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Сгенерировать заново
                  </button>
                </div>
              </div>

              {/* Hook Card */}
              {result.hook && (
                <div className="space-y-2.5">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>Хук-ролик ({result.hook.isVertical ? '9:16' : '16:9'})</span>
                  </div>
                  <div className="rounded-xl border border-amber-500/30 bg-zinc-900/70 p-4">
                    <div className={`flex flex-col gap-4 ${result.hook.isVertical ? 'sm:flex-row' : ''}`}>
                      <div
                        className={`overflow-hidden rounded-lg border border-zinc-800 bg-black ${
                          result.hook.isVertical
                            ? 'mx-auto w-full max-w-[230px] shrink-0 aspect-[9/16]'
                            : 'w-full aspect-video'
                        }`}
                      >
                        <video
                          controls
                          preload="metadata"
                          playsInline
                          poster={
                            result.hook.thumbnailFilename
                              ? api.getNarrativeClipFileUrl(projectId, job.jobId, result.hook.thumbnailFilename)
                              : undefined
                          }
                          src={api.getNarrativeClipFileUrl(projectId, job.jobId, result.hook.filename)}
                          className="h-full w-full object-contain"
                        />
                      </div>
                      <div className="flex min-w-0 flex-1 flex-col justify-between space-y-3">
                        <div className="space-y-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <h4 className="text-base font-bold text-white">{result.hook.title}</h4>
                            <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300">
                              {formatDuration(result.hook.duration)}
                            </span>
                            <span className="text-[11px] text-zinc-500">
                              {formatBytes(result.hook.size)}
                            </span>
                          </div>
                          {result.hook.postCaption && (
                            <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-3 text-xs leading-relaxed text-zinc-300">
                              {result.hook.postCaption}
                            </div>
                          )}
                          {result.hook.beats && result.hook.beats.length > 0 && (
                            <details className="text-xs text-zinc-400">
                              <summary className="cursor-pointer font-medium hover:text-zinc-200">
                                Монтажный лист ({result.hook.beats.length} фрагментов)
                              </summary>
                              <ul className="mt-2 space-y-1.5 pl-1">
                                {result.hook.beats.map((b, i) => (
                                  <li key={i} className="leading-snug text-zinc-400">
                                    <span className="font-mono text-[10px] text-amber-400/90">
                                      [{b.timecodeLabel}]
                                    </span>{' '}
                                    {b.chapterTag && (
                                      <span className="font-semibold text-zinc-300">{b.chapterTag}: </span>
                                    )}
                                    {b.text}
                                  </li>
                                ))}
                              </ul>
                            </details>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <a
                            href={api.getNarrativeClipFileUrl(projectId, job.jobId, result.hook.filename, true)}
                            download={result.hook.filename}
                            className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-bold text-white transition-colors hover:bg-brand-500"
                          >
                            <Download className="h-3.5 w-3.5" />
                            Скачать MP4
                          </a>
                          <a
                            href={api.getNarrativeClipFileUrl(projectId, job.jobId, result.hook.srtFilename, true)}
                            download={result.hook.srtFilename}
                            className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
                          >
                            <FileText className="h-3.5 w-3.5" />
                            SRT
                          </a>
                          {result.hook.postCaption && (
                            <button
                              type="button"
                              onClick={() => handleCopy('hook', result.hook!.postCaption)}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
                            >
                              {copiedId === 'hook' ? (
                                <Check className="h-3.5 w-3.5 text-emerald-400" />
                              ) : (
                                <Copy className="h-3.5 w-3.5" />
                              )}
                              {copiedId === 'hook' ? 'Скопировано' : 'Копировать пост'}
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Narrative Clips List */}
              {result.clips.length > 0 && (
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    <Film className="h-3.5 w-3.5" />
                    <span>Нарративные срезки ({result.clips.length})</span>
                  </div>
                  <div className="grid grid-cols-1 gap-4">
                    {result.clips.map((clip) => (
                      <div
                        key={clip.id}
                        className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4"
                      >
                        <div className={`flex flex-col gap-4 ${clip.isVertical ? 'sm:flex-row' : 'md:flex-row'}`}>
                          <div
                            className={`overflow-hidden rounded-lg border border-zinc-800 bg-black shrink-0 ${
                              clip.isVertical
                                ? 'mx-auto w-full max-w-[200px] aspect-[9/16]'
                                : 'w-full md:w-72 aspect-video'
                            }`}
                          >
                            <video
                              controls
                              preload="metadata"
                              playsInline
                              poster={
                                clip.thumbnailFilename
                                  ? api.getNarrativeClipFileUrl(projectId, job.jobId, clip.thumbnailFilename)
                                  : undefined
                              }
                              src={api.getNarrativeClipFileUrl(projectId, job.jobId, clip.filename)}
                              className="h-full w-full object-contain"
                            />
                          </div>
                          <div className="flex min-w-0 flex-1 flex-col justify-between space-y-2.5">
                            <div className="space-y-1.5">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="rounded bg-brand-600/20 px-1.5 py-0.5 text-[11px] font-bold text-brand-300">
                                  #{clip.index}
                                </span>
                                <h4 className="text-sm font-bold text-white">{clip.title}</h4>
                                <span className="rounded-md bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
                                  {clip.timecodeLabel}
                                </span>
                                <span className="text-[11px] text-zinc-500">
                                  {formatDuration(clip.duration)} · {formatBytes(clip.size)}
                                </span>
                              </div>
                              {clip.summary && (
                                <p className="text-xs leading-relaxed text-zinc-400">{clip.summary}</p>
                              )}
                              {(clip.postCaption || clip.hook) && (
                                <div className="rounded-lg border border-zinc-800 bg-zinc-950/80 p-2.5 text-xs leading-relaxed text-zinc-300">
                                  {clip.postCaption || clip.hook}
                                </div>
                              )}
                            </div>
                            <div className="flex flex-wrap items-center gap-2 pt-1">
                              <a
                                href={api.getNarrativeClipFileUrl(projectId, job.jobId, clip.filename, true)}
                                download={clip.filename}
                                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-bold text-white transition-colors hover:bg-brand-500"
                              >
                                <Download className="h-3.5 w-3.5" />
                                MP4
                              </a>
                              <a
                                href={api.getNarrativeClipFileUrl(projectId, job.jobId, clip.srtFilename, true)}
                                download={clip.srtFilename}
                                className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
                              >
                                <FileText className="h-3.5 w-3.5" />
                                SRT
                              </a>
                              {(clip.postCaption || clip.hook) && (
                                <button
                                  type="button"
                                  onClick={() => handleCopy(clip.id, clip.postCaption || clip.hook)}
                                  className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
                                >
                                  {copiedId === clip.id ? (
                                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                                  ) : (
                                    <Copy className="h-3.5 w-3.5" />
                                  )}
                                  {copiedId === clip.id ? 'Скопировано' : 'Копировать пост'}
                                </button>
                              )}
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Configuration Form */}
          {!isRunning && (showForm || !isCompleted) && (
            <form onSubmit={handleStart} className="space-y-5">
              {isFailed && job?.error && (
                <div className="flex items-start gap-2.5 rounded-xl border border-red-500/30 bg-red-500/10 p-3.5 text-xs text-red-200">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                  <div className="space-y-0.5">
                    <div className="font-semibold">Предыдущая генерация завершилась ошибкой</div>
                    <div className="break-words text-red-300/90">{job.error}</div>
                  </div>
                </div>
              )}

              {/* Format selector */}
              <div>
                <label className="mb-2 block text-xs font-semibold uppercase tracking-wide text-zinc-400">
                  Формат роликов (срезки + хук)
                </label>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                  {(
                    [
                      {
                        id: 'original' as NarrativeClipFormat,
                        label: 'Оригинальный',
                        note: sourceOrientationHint,
                        Icon: Maximize,
                      },
                      {
                        id: 'horizontal' as NarrativeClipFormat,
                        label: 'Горизонтальный 16:9',
                        note: '1920×1080',
                        Icon: Monitor,
                      },
                      {
                        id: 'vertical' as NarrativeClipFormat,
                        label: 'Вертикальный 9:16',
                        note: '1080×1920 · Shorts / Reels',
                        Icon: Smartphone,
                      },
                    ] as const
                  ).map(({ id, label, note, Icon }) => {
                    const active = format === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setFormat(id)}
                        className={`flex items-center gap-3 rounded-xl border p-3 text-left transition-all ${
                          active
                            ? 'border-brand-500 bg-brand-600/15 text-white ring-1 ring-brand-500/40'
                            : 'border-zinc-800 bg-zinc-900/70 text-zinc-300 hover:border-zinc-700 hover:bg-zinc-900'
                        }`}
                      >
                        <Icon className={`h-5 w-5 shrink-0 ${active ? 'text-brand-400' : 'text-zinc-500'}`} />
                        <div className="min-w-0">
                          <div className="text-xs font-bold">{label}</div>
                          <div className={`truncate text-[11px] ${active ? 'text-brand-200/80' : 'text-zinc-500'}`}>
                            {note}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
                <p className="mt-1.5 text-[11px] text-zinc-500">
                  Выбранный формат применяется ко всем нарративным срезкам и к хук-ролику.
                </p>
              </div>

              {/* Count + Hook toggle */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-2 block text-xs font-semibold uppercase tracking-wide text-zinc-400">
                    Количество историй
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    {[2, 3, 4].map((n) => (
                      <button
                        key={n}
                        type="button"
                        onClick={() => setClipCount(n)}
                        className={`rounded-xl border py-2.5 text-sm font-bold transition-all ${
                          clipCount === n
                            ? 'border-brand-500 bg-brand-600 text-white'
                            : 'border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-700'
                        }`}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label className="mb-2 block text-xs font-semibold uppercase tracking-wide text-zinc-400">
                    Хук-ролик
                  </label>
                  <label className="flex cursor-pointer items-center justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 px-3.5 py-2.5 transition-colors hover:border-zinc-700">
                    <div>
                      <div className="text-xs font-semibold text-white">Собрать хук-трейлер</div>
                      <div className="text-[11px] text-zinc-500">
                        25–45 сек · титры, главы, динамические субтитры
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={includeHook}
                      onChange={(e) => setIncludeHook(e.target.checked)}
                      className="h-4 w-4 accent-brand-500"
                    />
                  </label>
                </div>
              </div>

              {/* LLM Model + Focus */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <label className="block">
                  <span className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-zinc-400">
                    Модель LLM (OpenRouter)
                  </span>
                  <input
                    type="text"
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    placeholder={DEFAULT_NARRATIVE_CLIPS_MODEL}
                    className="w-full rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2.5 text-xs text-white outline-none focus:border-brand-500"
                  />
                </label>

                <label className="block">
                  <span className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-zinc-400">
                    Фокус / акцент (необязательно)
                  </span>
                  <input
                    type="text"
                    value={focus}
                    onChange={(e) => setFocus(e.target.value)}
                    placeholder="личные истории, наука, острые тезисы…"
                    className="w-full rounded-xl border border-zinc-800 bg-zinc-900 px-3 py-2.5 text-xs text-white outline-none focus:border-brand-500"
                  />
                </label>
              </div>

              {/* Branding */}
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5 space-y-3">
                <label className="flex cursor-pointer items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold text-white">Брендинг {defaultBrandName || 'ИИ Борщ'}</div>
                    <div className="text-[11px] text-zinc-500">
                      Плашка в углу клипов и финальная карточка хука с логотипом
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={branding}
                    onChange={(e) => setBranding(e.target.checked)}
                    className="h-4 w-4 accent-brand-500"
                  />
                </label>
              </div>

              {submitError && (
                <div className="flex items-start gap-2 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{submitError}</span>
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                {isCompleted && (
                  <button
                    type="button"
                    onClick={() => setShowForm(false)}
                    className="rounded-xl bg-zinc-800 px-4 py-2.5 text-xs font-medium text-zinc-300 transition-colors hover:bg-zinc-700"
                  >
                    Назад к результатам
                  </button>
                )}
                <button
                  type="submit"
                  disabled={submitting}
                  className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-sm font-bold text-white shadow-lg shadow-brand-500/20 transition-all hover:bg-brand-500 disabled:opacity-60"
                >
                  {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  {submitting ? 'Запускаю…' : 'Сгенерировать клипы'}
                </button>
              </div>
            </form>
          )}
        </div>
      </div>
    </div>
  );
};
