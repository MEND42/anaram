# Hosting Anaram for invited experts (Mac Studio + Cloudflare Tunnel)

The app listens only on this Mac (127.0.0.1). Cloudflare Tunnel gives it an https address without opening a port at home.
In private mode (the default of `scripts/anaram.sh`) nothing is served without a personal invite link.

## 1. Start
    scripts/anaram.sh start        # models + app on http://127.0.0.1:8000
    scripts/anaram.sh status
Needs about 20 GB of the 36 GB memory. Stop the old `anaram-4b` server first; it holds about 9 GB.

## 2. Invite people
    .venv/bin/python -m anaram.cli invite "Your name" --role admin --base-url https://anaram.gandomai.com
    .venv/bin/python -m anaram.cli invite "Expert name" --base-url https://anaram.gandomai.com
    .venv/bin/python -m anaram.cli invites                       # who, last seen, how much they did
    .venv/bin/python -m anaram.cli invites --revoke "Expert name"
On this Mac the site opens without a link; through the internet everyone needs one. Links open the main site with a short guide; testers judge answers there and find short tasks at `/review`. Admins can open `/api/capture/progress` and `/api/export/reviews.jsonl` (also `questions`, `labels`).

## 2b. Short test at a temporary address (no domain needed)
    scripts/online.sh start                    # invited people only
    scripts/online.sh start a@x.com b@y.com    # also asks for a code sent to these addresses
    scripts/online.sh stop

It says "online" only after the address really opens. The address changes at every start, so old links stop working.
On 2026-12-15 Cloudflare connected but never published the address in DNS (6 tries); the domain in section 3 is the fallback.
The web app runs inside a macOS sandbox (`app.sb`): it can read only this project, write only `data/`, and reach only the local models.

## 2c. Live now: https://anaram.diwanberlin.com (since 2026-12-15)
    scripts/anaram.sh start && scripts/online.sh domain anaram.diwanberlin.com     # after every restart of the Mac
    scripts/online.sh stop                                                        # take it offline
    http://127.0.0.1:8000/people       # invite, renew and cancel people in the browser; or with the commands:
    .venv/bin/python -m anaram.cli invite "Name" --base-url https://anaram.diwanberlin.com
    .venv/bin/python -m anaram.cli invites --revoke "Name"

Keep `~/.cloudflared/` secret: it controls addresses under diwanberlin.com.

## 3. Put it online at anaram.gandomai.com
`gandomai.com` is served by Hostinger's name servers. Cloudflare Tunnel needs the domain on Cloudflare (the free plan is enough).
Owner, once:
1. dash.cloudflare.com > Add a domain > `gandomai.com` > Free. Cloudflare copies the existing records.
2. Check the copied list against `dns_before_move.txt` (website A records, the two MX records, all TXT records). Set mail records to "DNS only".
3. Hostinger > Domains > gandomai.com > Nameservers > enter the two names Cloudflare shows. It usually switches within hours.
Then on this Mac (cloudflared is Cloudflare's own connector, from github.com/cloudflare/cloudflared/releases):

    cloudflared tunnel login                       # approve in the browser
    cloudflared tunnel create anaram
    cloudflared tunnel route dns anaram anaram.gandomai.com
    cloudflared tunnel run --url http://127.0.0.1:8000 anaram

Do not set `httpHostHeader` to 127.0.0.1: the app treats direct visits from this Mac as the owner.

## 4. Keep it running
    deploy/mac-studio/install_autostart.sh            # start at login, restart what dies, nightly backup
    deploy/mac-studio/install_autostart.sh --remove
Also: System Settings > Energy > prevent automatic sleeping, and "start up automatically after a power failure".
Off-site copy of the reviews: set `ANARAM_BACKUP_TARGET=user@your-vps:/backups` for `scripts/backup_reviews.sh`.

## Why not the 2-CPU VPS in `HOSTINGER_KVM2_DEPLOY.md`
Its 8 GB cannot hold the answer model (14 GB), and it has no GPU. Use it for the off-site backup.
