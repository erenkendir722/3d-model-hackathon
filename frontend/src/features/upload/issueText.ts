import type { Issue, IssueCode } from '../../api/types';
import { tr } from '../../i18n/tr';

/** Önce tr.ts metni; bilinmeyen kodda backend'in mesajı (docs/api.md). */
export function issueText(issue: Issue): string {
  return (tr.issues as Record<string, string>)[issue.code] ?? issue.message;
}

/** İş bittikten sonra dönen uyarı: geçmiş zamanlı metin (ör. "yedek yolla oluşturuldu"); yoksa issueText. */
export function jobWarningText(issue: Issue): string {
  return (tr.jobWarnings as Record<string, string>)[issue.code] ?? issueText(issue);
}

/** Modelin kişiye özgü olmadığını söyleyen iş uyarıları: düzenleme ekranında modelin üstünde kırmızı gösterilir. */
export const NOT_PERSONAL_CODES: readonly IssueCode[] = ['PLACEHOLDER_HEAD', 'AVERAGE_FACE'];

/** İş uyarılarını ayırır: model kişiye özgü değil (kırmızı, üstte) ve diğer yedek yollar (sarı, altta). */
export function splitJobWarnings(warnings: readonly Issue[]): { notPersonal: Issue[]; other: Issue[] } {
  const notPersonal = warnings.filter((w) => NOT_PERSONAL_CODES.includes(w.code));
  const other = warnings.filter((w) => !NOT_PERSONAL_CODES.includes(w.code));
  return { notPersonal, other };
}
