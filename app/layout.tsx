import type { Metadata } from 'next';
import { JetBrains_Mono } from 'next/font/google';
import './globals.css';

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'ACCRETE — Electrostatic Space-Habitat Simulator',
  description:
    'Interactive 3D zero-G electrostatic space-habitat simulator with WebGPU/TSL compute shaders, organic space coral accretion, and solar flare radiation stress testing.',
  openGraph: {
    title: 'ACCRETE — Electrostatic Space-Habitat Simulator',
    description:
      'Construct conductive orbital truss skeletons, accrete ionized metallic dust into radiation vaults, and stress-test against solar flares and micrometeoroids.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'ACCRETE — Electrostatic Space-Habitat Simulator',
    description:
      'Interactive 3D zero-G electrostatic space-habitat simulator.',
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={jetbrainsMono.variable}>
      <body className="font-mono antialiased bg-[#09090b] text-[#fafafa]" suppressHydrationWarning>
        {children}
      </body>
    </html>
  );
}
