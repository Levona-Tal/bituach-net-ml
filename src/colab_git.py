# GenAI-assisted (Claude): code written together with Claude, reviewed and run by Levona Tal.
"""
Helpers for working with the GitHub repo from Google Colab.

The GitHub token is read from Colab Secrets (key name: GH_TOKEN) at run time.
It is never written in the code, and it is hidden in any printed git output.
"""
import subprocess

REPO_URL = "https://github.com/Levona-Tal/bituach-net-ml.git"


def push_to_github(message, paths=("data/processed", "figures"), repo_url=REPO_URL):
    """git pull --rebase, add the given paths, commit and push (token from Colab Secrets)."""
    from google.colab import userdata          # only available inside Colab
    token = userdata.get("GH_TOKEN")
    url = repo_url.replace("https://", f"https://{token}@")

    def run(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print((r.stdout + r.stderr).replace(token, "***").strip())
        return r.returncode

    run(["git", "pull", "--rebase", url, "main"])
    run(["git", "add", *paths])
    if run(["git", "commit", "-m", message]) != 0:
        print("Nothing new to commit.")
        return
    if run(["git", "push", url, "HEAD:main"]) == 0:
        print("Pushed to GitHub ✓")
