/**
 * OAuth popup bridge routes intentionally stay outside normal session UI.
 * AuthProvider in the root layout skips initializeAuth for /oauth/* so the
 * popup cannot race-refresh cookies and log out the opener.
 */
export default function OAuthLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
