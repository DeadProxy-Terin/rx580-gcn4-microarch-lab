# Arch Linux Dual-UKI 4-CU Isolation & Ephemeral Sandbox Setup

This setup creates a non-destructive secondary Unified Kernel Image (`systemd-boot` + `mkinitcpio`) that reduces a 36-CU Radeon RX 580 symmetrically down to **4 CUs (1 CU per Shader Engine)** while leaving the default 36-CU boot entry untouched.

> **Warning:** Replace `<YOUR-ROOT-PARTUUID>` with your actual root partition `PARTUUID` (check `bootctl status` or `blkid`) and adjust `amdgpu.disable_cu` if your GPU has a different Shader Engine / CU count.

## 1. Kernel Command Line (`/etc/kernel/cmdline-4cu`)

Keep `CU 0` active in each of the 4 Shader Engines (`SE 0..3`) and disable CUs `1..8` per SE (`32` CUs disabled, `4` CUs active = `256` Stream Processors). Boot into `multi-user.target` so `SDDM` / your primary desktop does not start automatically:

```text
root=PARTUUID=<YOUR-ROOT-PARTUUID> rw systemd.unit=multi-user.target amdgpu.disable_cu=0.0.1,0.0.2,0.0.3,0.0.4,0.0.5,0.0.6,0.0.7,0.0.8,1.0.1,1.0.2,1.0.3,1.0.4,1.0.5,1.0.6,1.0.7,1.0.8,2.0.1,2.0.2,2.0.3,2.0.4,2.0.5,2.0.6,2.0.7,2.0.8,3.0.1,3.0.2,3.0.3,3.0.4,3.0.5,3.0.6,3.0.7,3.0.8
```

## 2. Secondary OS Label (`/etc/os-release-4cu`)

```bash
sed 's/^PRETTY_NAME=.*/PRETTY_NAME="Arch Linux [4-CU Lab]"/' /etc/os-release | sudo tee /etc/os-release-4cu >/dev/null
```

## 3. Dual Preset in `/etc/mkinitcpio.d/linux.preset`

```ini
PRESETS=('default' 'gpu4cu')

default_uki="/boot/EFI/Linux/arch-linux.efi"
default_options="--splash /usr/share/systemd/bootctl/splash-arch.bmp"

gpu4cu_uki="/boot/EFI/Linux/arch-linux-4cu.efi"
gpu4cu_cmdline="/etc/kernel/cmdline-4cu"
gpu4cu_options="--splash /usr/share/systemd/bootctl/splash-arch.bmp --osrelease /etc/os-release-4cu"
```

Lock the default entry in `/boot/loader/loader.conf` (`default arch-linux.efi`, `timeout 5`), then rebuild with `sudo mkinitcpio -P` and verify via `bootctl list`.

## 4. Running the Ephemeral Display Sandbox

After booting into `Arch Linux [4-CU Lab]` and logging into TTY:

```bash
# Option A: Minimal Wayland compositor + ephemeral Podman container
labwc -s foot
# Inside foot:
./4cu-sandbox.sh

# Option B: Launch your regular desktop on top of the 4-CU kernel
sudo systemctl start graphical.target
```

See [setup/4cu-sandbox.sh](./4cu-sandbox.sh) for the rootless Podman Wayland/XWayland `/dev/dri` launcher.
