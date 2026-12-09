from pathlib import Path
from urllib.request import urlretrieve


class Downloader:
    def __init__(self, download_dir="data"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def download(self, url, filename=None):
        if filename is None:
            filename = url.rsplit("/", 1)[-1]

        destination = self.download_dir / filename

        if destination.exists() and destination.stat().st_size > 0:
            print(f"Ya descargado: {filename}")
            return destination

        print(f"Descargando: {filename}")

        temporary = destination.with_name(destination.name + ".tmp")

        try:
            urlretrieve(url, temporary)

            if temporary.stat().st_size == 0:
                raise ValueError(f"Descarga vacía: {filename}")

            temporary.replace(destination)

        except Exception:
            temporary.unlink(missing_ok=True)
            raise

        print(f"Descargado: {destination}")
        return destination
