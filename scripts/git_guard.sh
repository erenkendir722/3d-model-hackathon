#!/usr/bin/env bash
# Claude Code kancası (.claude/settings.json):
#   start → oturum başında: geride / ayrışmış / commit edilmemiş iş varsa PULL uyarısı (+ Claude'a bağlam)
#   end   → her tur sonunda: commit ya da push edilmemiş iş varsa PUSH hatırlatması
# Çıktı her zaman geçerli JSON, çıkış kodu her zaman 0 (oturumu asla bloklamaz). bash 3.2 (macOS) uyumlu.

MODE=${1:-start}
NL=$'\n'

json_escape() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\t'/ }
  s=${s//$'\r'/}
  s=${s//$'\n'/\\n}
  printf '%s' "$s"
}

# $1 = kullanıcıya gösterilecek mesaj, $2 = Claude'a bağlam (yalnız start). İkisi de boş olabilir.
emit() {
  local msg ctx
  msg=$(json_escape "$1")
  ctx=$(json_escape "$2")
  if [ -n "$2" ] && [ -n "$1" ]; then
    printf '{"systemMessage":"%s","hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"%s"}}\n' "$msg" "$ctx"
  elif [ -n "$2" ]; then
    printf '{"hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":"%s"}}\n' "$ctx"
  elif [ -n "$1" ]; then
    printf '{"systemMessage":"%s"}\n' "$msg"
  else
    printf '{}\n'
  fi
}

cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || { emit "" ""; exit 0; }
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { emit "" ""; exit 0; }

branch=$(git symbolic-ref --short -q HEAD 2>/dev/null || echo "(detached)")
dirty=$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')

if [ "$MODE" = "start" ]; then
  warnings=""
  add() { warnings="${warnings:+$warnings$NL}$1"; }

  if GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=10 fetch --quiet origin 2>/dev/null; then
    if git rev-parse -q --verify origin/main >/dev/null 2>&1; then
      behind_main=$(git rev-list --count HEAD..origin/main 2>/dev/null || echo 0)
      if [ "${behind_main:-0}" -gt 0 ]; then
        if [ "$branch" = "main" ]; then
          add "⬇️ main, origin/main'in $behind_main commit gerisinde → işe başlamadan: git pull --rebase origin main"
        else
          add "⬇️ '$branch' dalı origin/main'in $behind_main commit gerisinde → make sync  (= git fetch origin && git rebase origin/main)"
        fi
      fi
    fi
    if upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null); then
      set -- $(git rev-list --left-right --count "$upstream...HEAD" 2>/dev/null)
      up_behind=${1:-0}
      up_ahead=${2:-0}
      if [ "$up_behind" -gt 0 ] && [ "$up_ahead" -gt 0 ]; then
        add "⚠️ '$branch' ile $upstream ayrışmış ($up_ahead yerel / $up_behind uzak commit) → make sync"
      elif [ "$up_behind" -gt 0 ] && [ "$branch" != "main" ]; then
        add "⬇️ $upstream üzerinde $up_behind yeni commit var → git pull --rebase"
      fi
    fi
  else
    add "⚠️ git fetch başarısız (ağ ya da kimlik doğrulama?). Uzak değişiklikler kontrol edilemedi; işe başlamadan elle: git pull --rebase"
  fi
  [ "$dirty" -gt 0 ] && add "📝 $dirty dosyada commit edilmemiş değişiklik var (önceki işten kalmış olabilir)."
  [ "$branch" != "main" ] && add "🌿 '$branch' dalındasın; iş doğrudan main'de yapılır (CLAUDE.md §1) → git switch main"

  ctx="Git kuralı (CLAUDE.md §1): iş doğrudan main'de yapılır; dal ya da PR açılmaz. Görevden ÖNCE git pull --rebase origin main; SONRA, kullanıcı isteyince, yalnız bu görevin dosyaları commit edilir ve git push origin main. Aktif dal: $branch."
  if [ -n "$warnings" ]; then
    emit "Git senkron uyarısı:${NL}${warnings}" "${ctx}${NL}Oturum başı durum:${NL}${warnings}${NL}Dosya düzenlemeden önce kullanıcıya bu durumu bildir ve senkronu öner."
  else
    emit "✅ Git: '$branch' güncel." "$ctx"
  fi
  exit 0
fi

if [ "$MODE" = "end" ]; then
  if git rev-parse --abbrev-ref --symbolic-full-name '@{u}' >/dev/null 2>&1; then
    unpushed=$(git rev-list --count '@{u}..HEAD' 2>/dev/null || echo 0)
  else
    unpushed=$(git rev-list --count HEAD --not --remotes 2>/dev/null || echo 0)
  fi
  parts=""
  [ "$dirty" -gt 0 ] && parts="$dirty dosya commit edilmedi"
  [ "${unpushed:-0}" -gt 0 ] && parts="${parts:+$parts; }$unpushed commit push edilmedi"
  if [ -n "$parts" ]; then
    emit "⬆️ Push hatırlatması ($branch): $parts → git add <dosyalar> && git commit -m \"...\" && git push origin main" ""
  else
    emit "" ""
  fi
  exit 0
fi

emit "" ""
exit 0
