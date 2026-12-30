import { EN, switchLanguage, t } from '../lib/lang'
interface TopBarProps {
  studyId: string | null
  busy: boolean
  onReset: () => void
  onOpenHistory: () => void
}

export function TopBar({ studyId, busy, onReset, onOpenHistory }: TopBarProps) {
  return (
    <header className="relative z-20 flex h-16 shrink-0 items-center gap-3 px-5 lg:px-8">
      <button type="button" onClick={onReset} className="flex cursor-pointer items-center gap-2.5 rounded-lg">
        <img src="/favicon-512.png" alt="" className="h-9 w-9" />
        <span className={`text-[1.25rem] font-semibold ${studyId || busy ? 'max-sm:sr-only' : ''}`}>SmartLiva</span>
      </button>
      {studyId && <span className="tnum text-ink-muted ml-2 hidden text-[0.9rem] sm:inline">{studyId}</span>}
      <nav className="ml-auto flex items-center gap-2 whitespace-nowrap">
        {!studyId && !busy && (
          <button type="button" lang={EN ? 'th' : 'en'} onClick={switchLanguage} className="hover:bg-sunken min-h-11 cursor-pointer rounded-lg px-3 font-medium">
            {EN ? 'ไทย' : 'English'}
          </button>
        )}
        <button type="button" onClick={onOpenHistory} className="hover:bg-sunken min-h-11 cursor-pointer rounded-lg px-3 font-medium">
          {t('ผลที่บันทึก', 'Saved results')}
        </button>
        {(studyId || busy) && (
          <button type="button" onClick={onReset} className="btn btn-quiet">
            {busy ? t('ยกเลิก', 'Cancel') : t('ตรวจภาพใหม่', 'New image')}
          </button>
        )}
      </nav>
    </header>
  )
}
