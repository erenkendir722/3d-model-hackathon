/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend adresi. Boş = aynı köken (Vite proxy ya da make demo). Colab'da tünel URL'si. */
  readonly VITE_API_BASE?: string;
  /** "1" ya da "true": backend yerine sahte sunucu (src/api/mock.ts). Yalnız geliştirme için. */
  readonly VITE_MOCK_API?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
