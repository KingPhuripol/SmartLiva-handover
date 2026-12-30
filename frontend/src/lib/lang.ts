/**
 * Thai or English, fixed when the page loads.
 * ponytail: switching reloads the page, so the button is only shown before an image is open.
 */
export const EN = localStorage.getItem('lang') === 'en'
export const LANG = EN ? 'en' : 'th'
export const LOCALE = EN ? 'en-GB' : 'th-TH'
export const t = (th: string, en: string) => (EN ? en : th)

document.documentElement.lang = LANG

export function switchLanguage() {
  localStorage.setItem('lang', EN ? 'th' : 'en')
  location.reload()
}
