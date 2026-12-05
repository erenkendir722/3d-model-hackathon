/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend adresi. Boş = aynı köken (Vite proxy ya da make demo). Colab'da tünel URL'si. */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
