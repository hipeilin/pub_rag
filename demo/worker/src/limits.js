/**
 * limits.js: usage counting for the per-visitor rate limit and the daily cap.
 *
 * Runs inside one Durable Object (see index.js), so all requests are counted in one place
 * and the counts are exact. Storage is the Durable Object's SQLite database; `sql` is
 * `ctx.storage.sql`, or anything with the same exec() method (the tests use node:sqlite).
 *
 * Visitors are identified by a hash of their IP address and the date, so no IP address is
 * stored, and a visitor can't be followed from one day to the next. Rows from previous days
 * are deleted.
 */

const DAY_MS = 24 * 60 * 60 * 1000;

export class UsageCounter {
  constructor(sql) {
    this.sql = sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS counts (
      key TEXT PRIMARY KEY, day TEXT NOT NULL, n INTEGER NOT NULL)`);
  }

  count(key) {
    const rows = this.sql.exec("SELECT n FROM counts WHERE key = ?", key).toArray();
    return rows.length ? rows[0].n : 0;
  }

  /**
   * Count one question if the limits allow it.
   * limits: { perMinute, perDay, dailyCap } (questions); now: milliseconds since 1970.
   * Returns { ok: true, remainingToday } or { ok: false, reason, limit, retryAfter (seconds) }.
   */
  check(visitor, limits, now) {
    const day = new Date(now).toISOString().slice(0, 10);       // UTC date
    const minute = Math.floor(now / 60000);
    this.sql.exec("DELETE FROM counts WHERE day <> ?", day);

    const toMidnight = Math.ceil((DAY_MS - (now % DAY_MS)) / 1000);
    const toNextMinute = Math.ceil((60000 - (now % 60000)) / 1000);
    const keys = { total: "total", day: `d:${visitor}`, minute: `m:${minute}:${visitor}` };
    const total = this.count(keys.total);

    if (total >= limits.dailyCap) {
      return { ok: false, reason: "daily_cap", limit: limits.dailyCap, retryAfter: toMidnight };
    }
    if (this.count(keys.day) >= limits.perDay) {
      return { ok: false, reason: "visitor_day", limit: limits.perDay, retryAfter: toMidnight };
    }
    if (this.count(keys.minute) >= limits.perMinute) {
      return { ok: false, reason: "visitor_minute", limit: limits.perMinute, retryAfter: toNextMinute };
    }
    for (const key of Object.values(keys)) {
      this.sql.exec(`INSERT INTO counts (key, day, n) VALUES (?, ?, 1)
                     ON CONFLICT(key) DO UPDATE SET n = n + 1`, key, day);
    }
    return { ok: true, remainingToday: limits.dailyCap - total - 1 };
  }
}

/** Hex SHA-256 of the visitor's IP address and the UTC date. */
export async function visitorId(ip, now) {
  const day = new Date(now).toISOString().slice(0, 10);
  const bytes = new TextEncoder().encode(`${day}|${ip}`);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...hash].map((b) => b.toString(16).padStart(2, "0")).join("");
}
