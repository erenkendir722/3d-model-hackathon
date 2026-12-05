// Geliştirici sahnesinin girişi (src/dev/index.html). Üretim derlemesine girmez. Sahip: Anıl.
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { MantineProvider } from '@mantine/core';
import '@mantine/core/styles.css';
import { ViewerPlayground } from './ViewerPlayground';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MantineProvider defaultColorScheme="light">
      <ViewerPlayground />
    </MantineProvider>
  </StrictMode>,
);
