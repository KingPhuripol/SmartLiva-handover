import type { StudyRecord } from '../../domain'
import { HALT_HELP, HALT_MESSAGES, ORGAN_SEEN, QUALITY_REJECT_MESSAGES } from '../../config/messages'
import { t } from '../../lib/lang'

interface RejectScreenProps {
  study: StudyRecord
  onRetry: () => void
  onNewImage: () => void
}

/** Says what stopped the study and what to do about it. */
export function RejectScreen({ study, onRetry, onNewImage }: RejectScreenProps) {
  const { halt, quality, organ } = study
  if (!halt) return null
  const serviceDown = halt.reason === 'ENGINE_ERROR'
  const seen = halt.reason === 'NOT_LIVER_ULTRASOUND' ? ORGAN_SEEN[organ?.service?.verdict ?? ''] : undefined

  return (
    <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
      <section data-surface="dark" className="bg-page flex min-h-[40vh] flex-1 items-center justify-center p-5 lg:min-h-0">
        <img src={study.intake.source} alt={study.intake.fileName} className="max-h-[72vh] max-w-full opacity-60" />
      </section>
      <section role="alert" className="bg-card px-6 py-8 lg:w-[44%] lg:px-10">
        <h1 className="text-[1.7rem] font-semibold">{t(HALT_MESSAGES[halt.reason].th, HALT_MESSAGES[halt.reason].en)}</h1>
        {seen && <p className="mt-3 text-[1.1rem]">{seen}</p>}
        <p className="text-ink-muted mt-3 max-w-[34rem] text-[1.1rem]">{HALT_HELP[halt.reason]}</p>
        {quality && quality.rejections.length > 0 && (
          <ul className="border-line mt-6 border-t">
            {quality.rejections.map((code) => (
              <li key={code} className="border-line border-b py-3">
                {t(QUALITY_REJECT_MESSAGES[code].th, QUALITY_REJECT_MESSAGES[code].en)}
              </li>
            ))}
            <li className="tnum text-ink-muted py-3">
              {t('ภาพนี้มีขนาด', 'This image is')} {quality.measured.width} x {quality.measured.height} {t('พิกเซล', 'pixels')}
            </li>
          </ul>
        )}
        <div className="mt-8 flex flex-wrap gap-3">
          <button type="button" className="btn btn-primary" onClick={serviceDown ? onRetry : onNewImage}>
            {serviceDown ? t('ลองอีกครั้ง', 'Try again') : t('เลือกภาพใหม่', 'Choose another image')}
          </button>
          {serviceDown && (
            <button type="button" className="btn btn-quiet" onClick={onNewImage}>
              {t('เลือกภาพใหม่', 'Choose another image')}
            </button>
          )}
        </div>
      </section>
    </main>
  )
}
