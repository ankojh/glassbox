/** Runs in the private browser page, with its own workspace cookie. */
export async function removeWorkspace(models, names) {
  const tok = sessionStorage.getItem('glassbox.workspace');
  const headers = tok ? { 'X-Lab-Workspace': tok } : {};
  const go = (path, method, body) => fetch(path, { method, headers: body ? { ...headers, 'Content-Type': 'application/json' } : headers, body });
  const made = [...models], left = [];
  // A model can be saved just before its answer was read. Then only its name is known here.
  if (names.length) {
    const list = await go('/api/builder/models', 'GET').then((r) => r.json()).catch(() => null);
    for (const m of list?.models ?? []) if (names.includes(m.name) && !made.includes(m.id)) made.push(m.id);
  }
  if (made.length) await go('/api/model/unload', 'POST', '{}').catch(() => {});
  for (const id of made) { const r = await go('/api/builder/models/' + id, 'DELETE').catch(() => null); if (!r?.ok) left.push(id); }
  if (tok) {
    const r = await go('/api/workspace/delete', 'POST').catch(() => null);
    if (!r?.ok) left.push('workspace (' + (r?.status ?? 'no answer') + ')');
  }
  return left;
}
