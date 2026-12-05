import type { Issue } from '../../api/types';
import { tr } from '../../i18n/tr';

/** Önce tr.ts metni; bilinmeyen kodda backend'in mesajı (docs/api.md). */
export function issueText(issue: Issue): string {
  return (tr.issues as Record<string, string>)[issue.code] ?? issue.message;
}
