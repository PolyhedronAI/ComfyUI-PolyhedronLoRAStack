"""
Polyhedron FX -- the shared core of the FX family (v1230).

Pure numpy, no torch, no download. Every function here is the ground truth; web/js/ph_fx_core.js
mirrors the pipeline op for op for the in-node live preview (guard test_v1230_fx_dither holds the
two together on the same picture).

The pipeline of FX Dither (render):
    pre (brightness, contrast, gamma)
 -> pixel_scale (box-average down to the art grid)
 -> quantise with a dither (ordered / halftone screen / error diffusion), in one of three colour modes:
        luma -> palette : one channel (Rec.709 luma) to `depth` levels, each level a palette colour
        colour (palette): nearest palette colour in Oklab, error or threshold spread in Oklab
        rgb channels    : each channel on its own to `depth` levels (no palette)
 -> nearest-neighbour back to the source size.

Time: everything that varies between frames varies through (frame mod loop_frames) only, so with
loop_frames = N frame N equals frame 0 bit for bit -- a loop by construction, never by seam fix.

Error diffusion runs as a WAVEFRONT: pixels on the anti-diagonal t = K*y + x (K = widest backward
reach of the lower rows + 1) do not depend on each other, so a whole diagonal is quantised and its error spread in one
numpy step. The result is the raster-scan result (same arithmetic, same order of dependency);
only the float summation order into a target pixel may differ, which the parity guard measures in
pixels, not in bits. Serpentine scanning cannot be waved this way and is not offered.
"""
import math

import numpy as np

# ----------------------------------------------------------------------------- colour helpers

_LUMA = (0.2126, 0.7152, 0.0722)


def luma(rgb):
    """Rec.709 luma of an sRGB float array (..., 3) -> (...)."""
    return rgb[..., 0] * _LUMA[0] + rgb[..., 1] * _LUMA[1] + rgb[..., 2] * _LUMA[2]


def srgb_to_oklab(rgb):
    """sRGB (0..1, gamma) -> Oklab. Same maths as ph_pixel.srgb_to_oklab (kept local so the
    FX core imports nothing from the pixel stage)."""
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_], axis=-1)


def parse_hex(text):
    """'#RRGGBB' / 'RRGGBB' tokens -> (n,3) uint8. Junk tokens are skipped."""
    out = []
    for tok in str(text or "").replace(",", " ").split():
        t = tok.strip().lstrip("#")
        if len(t) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in t):
            out.append([int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)])
    return np.asarray(out, dtype=np.uint8).reshape(-1, 3)


def sort_by_luma(pal_u8):
    if len(pal_u8) < 2:
        return pal_u8
    key = luma(pal_u8.astype(np.float64) / 255.0)
    return pal_u8[np.argsort(key, kind="stable")]


# ----------------------------------------------------------------------------- palettes

HARDWARE = {
    "mono (black / white)": "000000 FFFFFF",
    "Game Boy (green)": "081820 346856 88C070 E0F8D0",
    "Game Boy (grey)": "000000 555555 AAAAAA FFFFFF",
    "CGA (mode 4, palette 1 high)": "000000 55FFFF FF55FF FFFFFF",
    "CGA / EGA 16": ("000000 0000AA 00AA00 00AAAA AA0000 AA00AA AA5500 AAAAAA "
                     "555555 5555FF 55FF55 55FFFF FF5555 FF55FF FFFF55 FFFFFF"),
    "C64 (Pepto)": ("000000 FFFFFF 68372B 70A4B2 6F3D86 588D43 352879 B8C76F "
                    "6F4F25 433900 9A6759 444444 6C6C6C 9AD284 6C5EB5 959595"),
    "ZX Spectrum": ("000000 0000D7 D70000 D700D7 00D700 00D7D7 D7D700 D7D7D7 "
                    "0000FF FF0000 FF00FF 00FF00 00FFFF FFFF00 FFFFFF"),
    "PICO-8": ("000000 1D2B53 7E2553 008751 AB5236 5F574F C2C3C7 FFF1E8 "
               "FF004D FFA300 FFEC27 00E436 29ADFF 83769C FF77A8 FFCCAA"),
    "NES (grey ramp)": "000000 505050 A0A0A0 FCFCFC",
    "amber terminal": "1A0E00 5C3A00 B07800 FFB000",
    "green phosphor": "001A00 004D00 00A000 33FF33",
    "paper and ink": "F4ECD8 1A1A1A",
}
HARDWARE_NAMES = list(HARDWARE.keys())
P_DUOTONE = "duotone (colour_a -> colour_b)"
P_IMAGE = "from image (colors)"
PALETTE_SOURCES = [P_DUOTONE, P_IMAGE] + HARDWARE_NAMES

# ----------------------------------------------------------------------------- dither tables

# Error-diffusion kernels: (taps [(dy, dx, weight)], divisor). All raster-scan, forward only.
DIFFUSION = {
    "floyd-steinberg": ([(0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1)], 16),
    "false floyd-steinberg": ([(0, 1, 3), (1, 0, 3), (1, 1, 2)], 8),
    "jarvis-judice-ninke": ([(0, 1, 7), (0, 2, 5), (1, -2, 3), (1, -1, 5), (1, 0, 7), (1, 1, 5), (1, 2, 3),
                             (2, -2, 1), (2, -1, 3), (2, 0, 5), (2, 1, 3), (2, 2, 1)], 48),
    "stucki": ([(0, 1, 8), (0, 2, 4), (1, -2, 2), (1, -1, 4), (1, 0, 8), (1, 1, 4), (1, 2, 2),
                (2, -2, 1), (2, -1, 2), (2, 0, 4), (2, 1, 2), (2, 2, 1)], 42),
    "burkes": ([(0, 1, 8), (0, 2, 4), (1, -2, 2), (1, -1, 4), (1, 0, 8), (1, 1, 4), (1, 2, 2)], 32),
    "sierra": ([(0, 1, 5), (0, 2, 3), (1, -2, 2), (1, -1, 4), (1, 0, 5), (1, 1, 4), (1, 2, 2),
                (2, -1, 2), (2, 0, 3), (2, 1, 2)], 32),
    "sierra two-row": ([(0, 1, 4), (0, 2, 3), (1, -2, 1), (1, -1, 2), (1, 0, 3), (1, 1, 2), (1, 2, 1)], 16),
    "sierra lite": ([(0, 1, 2), (1, -1, 1), (1, 0, 1)], 4),
    "atkinson": ([(0, 1, 1), (0, 2, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1)], 8),
    "stevenson-arce": ([(0, 2, 32), (1, -3, 12), (1, -1, 26), (1, 1, 30), (1, 3, 16),
                        (2, -2, 12), (2, 0, 26), (2, 2, 12), (3, -3, 5), (3, -1, 12), (3, 1, 12), (3, 3, 5)], 200),
    "shiau-fan": ([(0, 1, 4), (1, -2, 1), (1, -1, 1), (1, 0, 2)], 8),
    "shiau-fan 2": ([(0, 1, 8), (1, -3, 1), (1, -2, 1), (1, -1, 2), (1, 0, 4)], 16),
    "fan": ([(0, 1, 7), (1, -2, 1), (1, -1, 3), (1, 0, 5)], 16),
    "pigeon": ([(0, 1, 2), (0, 2, 1), (1, -2, 1), (1, -1, 2), (1, 0, 2), (1, 1, 2), (1, 2, 1),
                (2, -1, 1), (2, 0, 1), (2, 1, 1)], 14),
    "simple 2d": ([(0, 1, 1), (1, 0, 1)], 2),
}
DIFFUSION_NAMES = list(DIFFUSION.keys())


def _bayer(n):
    m = np.array([[0]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / float(m.size)


_CLUSTER4 = np.array([[12, 5, 6, 13], [4, 0, 1, 7], [11, 3, 2, 8], [15, 10, 9, 14]], dtype=np.float64)
_CLUSTER8 = np.array([
    [24, 10, 12, 26, 35, 47, 49, 37],
    [8, 0, 2, 14, 45, 59, 61, 51],
    [22, 6, 4, 16, 43, 57, 63, 53],
    [30, 20, 18, 28, 33, 41, 55, 39],
    [34, 46, 48, 36, 25, 11, 13, 27],
    [44, 58, 60, 50, 9, 1, 3, 15],
    [42, 56, 62, 52, 23, 7, 5, 17],
    [32, 40, 54, 38, 31, 21, 19, 29]], dtype=np.float64)


# 64x64 blue-noise ranks (void-and-cluster, seed 1230; werkzeug/fx/gen_bluenoise.py). One hex
# triplet per cell, row by row; a JS copy lives in ph_fx_core.js (the guard holds them equal).
BLUE_NOISE_64 = (
    "fe33c9bdc53ac7df0439eb95237e0c6561457e9061dc957d1804cd0bc62427a368002da5b4aca120407c4533241939dc3b90f04b3288e8e89cbcf7aa9ed0678aa174bad3f41c1c4fd0879315df29c0851a1fa7a430589998b7135bdcda456943",
    "d0a103de364d05c9016e2584ff5a4134c52eaa8411234918c6afa8989e1773aaf04e07ca68839d5a37f0d35a6fc6271d86dd80940b3171200eef02bc6a9379cc4e6b75683f9a04f02cbe433d59555e9e1d6aef1647cd81f6e219bfa2d818f6ba",
    "5a984c99cab5327d7e1a8c300bf74b90ff40bec6ede9a81e2eb6903c6897bf45beff717ca56eb196df9b6488af4ff258f025ff1e8c90525a9d401c7be14a5c4c461af3cb1f01d6dba240c4abe842341b7312e9bab100f465db5e83be4ba5aec2",
    "b1624e44077cf984caa0a87440dcd71f4d8b0f75cad02a6c028b56d4c1da0f1ccb903de44310cabff2b6124b54e62030ac44447b9fbb33b8f71c55948090ba25492212c325d7decfbfd64af73d5d24ac794047ff577cd238a4aa08876b50935e",
    "001f5cc990d6bb7280e37630ef2b1a4ad2d98849bc37048ef0779d545e8047a9ce31a233b857634d7a11db93cc770ce32ffbd5e0d15268cd97f2d993b35fb3bf5dc2aa046d59d8d321542655374c0638f8ff4a79298e5e8f1a1cfbfd8c8cec38",
    "621e256ce91355e7f2ae036601c99d7e4692fb4b691c6de760e9ec263ab97fa6cff1e62e85bd07f366bf1ef58cfe18e966997a0b4a25840b7c46b10b71b5123c27be69cc5efdd79cb53135ca59e6e964f96dadb50207801c9c635b528914c9cd",
    "806a4a38f186ed6d2211e711dbf590c9ae7507351fc12735122c92fc1395c4803db14d7755508036a93ec9e81f0d4a534c7f1b59e3d6c3926761ed3c2ea8e0e9f1b49eb2870ce381990e26824316b0818b604374b9cedb68bae53f86efeef46a",
    "2c6500cd3b37608414953fc825cbdb1663aaa948de29b82c41b9440a98a25a6eb71b93f98d9a95175e23afe45dc0a24bd9c1bd761d06ed30627afe45a4cc8702b5c2d4a85fe5250bd0b68525ff8d44ec11d2388b98f4d931bd540c791fd05bd3",
    "ddf08ff4286a221a20c4d4fd843a5545977fda4623cdff60e53b4669e2d2dde76ea2228cfccc5478d5e22cdec670c373b66880ab62cc4b49c3b093ae1ed682b8ef10421b3b6faa76069bd15c491e7180b1a37236fa414882d9def5fb207981ba",
    "aab98270a339e7c7880a52f9659f41932222efe0c39d134f1e94e6d43be443a92b504bb56a6e614b99f40128b1cfc554f71049e506a78f3fd6569887f524917f895c30a149f7a8ee48aeec1a2aafd71e7f7ce4165a0debc2461b24554437565b",
    "fe8588140be6499d8eac1ea9cee04ab275aaba449d6deaef5c57dba4618ef7d0d7ce88231373a122cb70f8b6351979a97dd4325e6c931e2100700c040b8cf6240aa453ccb761c211335dc68073b45132c064ecc8ad007473b446da8029eb0888",
    "262c5ad5192867a1ca5b08b23a0730e2b2e780bc7215fdec96f00fee2615709b25340daa5b797fcac803d7b3f5acee10129be8a4237ed57b42de23319f25dee1872505bd9a7e7b98a0273dc640109bef58bb31c48b7e8f2e3a608fecbab7440f",
    "4c67a70513b3b65f5e9d0108c1f4ea1899f8d603bf8bbfc92bfcad3a58d12479c4ea6050aa9f506fd0d152892c31fc7f6c02a6f0696452081d45c199ec5900394ffac1c9b73d1ea713458bfd18c6b1e1266f738e9844eebe1f907ef1286e09fa",
    "dbbf1ca88858e3b2a142c7ebaf2ff28f4698f230ad54d751b58483e15bf652b7c141867789d473301ee1bee21b777fea4a78a9090745251f9aaa2662799b7d4b719188c2a36914e7acdd2441c2305f8de1851d4df140fb68920a59c351e6f1ab",
    "8c73075c319252a760c8dde62165efcff45726eaa3c316471f5836a7e14fd38ff1c691f7e0eb28171a2d668e3d09fa64582dc7b92e79619c42004cc72afd5c0a7afc5b2ddaf340979452ed6ccbf8ed247b2fd56ab037b6400e02ac395fc0c627",
    "b1bcd06d4bc9fb596800c6b4a30329077b917c7ea293ad8807ef536ca3235eb08aa162c8bda55c7aed418ca43bb5f8311ddcd13e6142a1236e931854535f696d99867adbca1d9c9b862e870ec7e697ca65058c262539d9c84041d2b4fafc008b",
    "2813e79f30b5d3235fb304acef7868e669ac50d11532f3ffa184efe78970b7886f4c2743933f95022390c9d5d0ecc35a95e660aee7dc4d2f311c2e683fca4b22beba42f333a2f72c5f1b6dd905331b5cdd76aff0618e518927022a582e44277a",
    "909eeddf84808952575dacce164c063c56f0dc5601fb0898ba125e7951043e8f08dcbcb519a614e8d9d828312f734d56039f782c48e8d99b235c96febb20f8c7c566d14021faf4ab23a3eca90365f4768a40790a12b4ba376f4ba3abab1d1d7c",
    "57913c7df644aa7e47f437fc94c565248a7c1afc5bae2724d12592c47d72acf6860c8347a974138664f6baefaeac248dc3654ae3f6be0b2279cde9c8de530e87c68490bb327f4d67987eff0768c3df0299ba0aa5d0c1e3b395d50c1e8a6799c6",
    "c86b5b229c3a0fe7163e40beafd74ef75cf484a2d349801a195ef43048c220956b825f6d6e3d62c351f069b8e42ee7c49b6210a59437bd879b3bb0477f94bff8713ee223b86330fdbc4585c557909fb5ab0cb80eece6d1dad93dc2b527360f66",
    "7274c83a3f9391252f9f7d85306e1105a43367ce92963de98126379ca488e13bc59e2256b5a094791e40a3c070de8606f120f3850d2ffd556ced5aac610b609a4c222a0a5f1cce4c85c2f36bc18348cc97f8e348503a0f2ba4231817bfad7024",
    "889e67a3fd2a2debc11dfc76497616894bcca050dc54cb6737aa8dfdf07175d3adeb24b85ba9772f8f30581443ce0bcd3b771cb4d32c13d97d89f182e5820d3fa78553df0b708ae44e3fded47b17e552266458ec0077a8c7afb88cce39cef2d0",
    "97e6520a45b8847ea16787e1fe297b13bef635079ff7fccc1e76e1c1817a905d090ddc75891da13d8157b3383325017994ae8359bc716814c9d732dcbf76b9d1b06cd9d8a0c7840c25a93903138981a981bbfd92ad3e6c5f00e669fa2c47e1e6",
    "ff8dc179e19eac845501eb4c277a8e531d5fb0a25d5f68b043eda2524e735d9a746a51b8fc5a91649cb09256f8ffba684bbd8f016a15227af7f24750475911fd8a173195fa0ab9c0d0476660ba61f331107213e11cd4a1b93268384d58593b3e",
    "342bef410ca0f7099fdcc38870ecbf1c03fe6c9c66e341419b42b27bbb2d337f577fb2d446675801fed44e232ed4565a7bc2b38d6f828043b0c95059a6956314e7eeb8c471f67162e5fbea51ddc8454290575d03f6a87d9d2768f32c0080a116",
    "a8c5078fd24d739578130f0f9025dfe0882693f02e4cfabbbf1f3804b9751fd4dfc3e9c9b84e35242c059e3114ba5099ec8b244206e9e3310d5e5852eb836dc6124cded8f9b0c67d8023300de8cfc6ce907d9a6b2fe0b7e0052d95d040ea46ee",
    "611f0d05ed9332ac1485e4d3bac092edf2efa3bfd37493ab835663ce540ae308cbd870c657b3988b87a95cddf787839c57ec44150d1e4f8ba29bd273d65ada61df3771050a1d33a8a99fa623fb386399ae045c206076ddca8af320f4388c5296",
    "cf99a77d3a4367baf4d2c2b79ef7a3472c17598231e9dd390da54ba57731bbc5f7194f1a6d3d17b01fa51bf46eac9f7c9b920663aa7f2e68effbc45b6aa0cd93b3f103ac0febfcd65879e7d616e417e382fec8f045fee916c349673c59df2b63",
    "3ba1d2e2f4960d0ebe1eb622faa170d86af60f968fb728e5334e6d252f7e0a33877aca849344cb06e31ec6d6b5266748ccd904e717d607adce7621aab64e7d7ccd1da338322b89467400543f386ee164f7ad91f8b75810d5ba03fc77b24e8143",
    "71a5bfba9fcd39280095940bab16d7353876cf33f09cf18c60cc4592d4ae875b21c982ce203ed763ca13e8b94fd2d51902d356451f68c1a53b37ccab9f52f04e521cb835d6dd2125f454bdb76efdc9178a2acdd556e0e83cf8df5b30b0a63f62",
    "85ac812ae8e655acc5dd3032c4ce5952c97976ddd44ddfa17cbaead6a13fdf5672fe9449db3845be715b7de3de102f2f837b7ba096c523db06626edd89a5a7d9bff60e46c8450ad18b4c3f27b5c80cca3267ece798c744e3ebc7244d13309956",
    "43f00baad75c10cb1d69d4c58c1260f4c0751f2ecb2bbbdd03c41d6e52f7a0755b00999a737ae33ac54edd7b45600a49e2c1785b4d8a0eb99b80c16e006c3474639398acbe326e4a1b26677fd35294bec040505ffa02eca854a0f0c6a1b34ddb",
    "ebd64cd6bf0123e9bbf8c30f7cda545e4b43c3c655a108ad595f3a1dccdb801ebcc211ac5cccf80bbf888dc291c254747192f5ef18bc3d2cfbf9d49be12a811a38d8b15ee47b55609c2d83fd4ab215cbed8964d5c2c6131a788d06f7da55f11b",
    "20ca294d1362bfc5ce18dba6e2d107cd44778383b10e1726e1ea7294e4ecb793cd27f8fce2a2fa9f96a21db786d5308e972caebcb4f1a9c7322e9b906b73fdf3b6124cc044243bbb3db081ccf5056e6dee2327d0b05d486f5e89c749cc36fbd6",
    "ce170496b82be65445775d463ce9a37032f1ffcacada7ca425b37be8462808771eabdf134d67c0c43eb44f2af936cfee6641a07c9271068e7b90e5742129d4bf92c5d76869a6ef847298d226443db5d5a8f643711279653c4275ae6467f518c0",
    "2c9fed16a0afcb2a7191604e550ec11cfd6392955919d492b4982111dbf3fad8a7d3b66c0e0b7742e033938e0158e819a8b408da0f4d62cb2c11fdc4817ce6767109ea868dc8e1385e3a26e5b79498d00ac8aa1de2e515f7b5bbd941637735f5",
    "406b71564db765828bf276bbadf813b97629066782ee598e6b2573d6f2e0a1b4841463549b1fce8632c3cc9a1e11824fe5cb5753f88ea0e45ac4637ffcf05d4feb6237296e461df1312bfef221a1daf2fc66d8ba74a0a2bb4814920046e44a6d",
    "1b0ea07d2ad63858821dec5f31444bf59297a83df3343c53019f5591977d1d7e0f5b6c13741213da360d701f6c489c4e91d01833275ed181d66fb9a661f8b5e1fa505af1b77a5b1c53709d63b3c7829aa6edc427228cd8a4d320670cfe4f5c1d",
    "695936023481f86be24e4e3a961d291338e14d8be5865225a4e43ccbc396b00eea83dcd9a6a539b0717d3c0baa8935f26dcee0c940e2f922b4e974beafa303239ef982ad26f3f276860cf2935b94d3454816dc285f3e9e487198fb79d627c85d",
    "363d68c829d77280ed5fca3408659a742cb66963e9f9e5ec75be700d96804fb96a26c3fb056e5790cef37c6078300de01bba663d797158abc67f5096d52c6e4396a3c1902f3eea866d5fac4a421872b0b3ffeb269417c5db6b7f7333ebafff28",
    "7975b12022e4ed08fad9f789fdc3a7b11e21a04098172d1cb4e29c88abcedc00a17b1f9f6c1328476c65a39d3a985f2a5107e5b80657e208d5a9b168f6177991a13a9c150fb8fe2417f9e934beb5a5d8dd2e56cd3a402a28f5718c4091ddc121",
    "a27bafe46674b413d91be2a8bb887119b270f057ecabf486958541fca14b9ee5fdb3dd59beb8730f666b21e59f41eade284d9612d47d1f133c6b35269fd5c1201d95fe475232d8c857a079c577b35bce284dbd70a01f72abcca3eee63ec4951c",
    "fd03a606b864cf553eab7ca249ceae63d99255831cdac675e31364c6770b42bf0030219f5919c7d91b2ef9177811aca76bd87afe5a2bc3befcd113f6dfebf038db186170fced1cb965eda6af1403132cb1b9e1ea8495d41554b233699e818259",
    "ae191574d490147f947f39546c200dd55409c708ebbc01fc035815aa1261ce28f54c0a5e74f282e9b4fc34ae298edbd709338ccdc73f06d82fb0426901b7ede918834a3a7026d9664528392a9f979ab66e0653dfe8cc2391c77be601ced28448",
    "5e1dabc16f0aa406250aae56313a0db557a0fbe0ea736edea235c0e981907d1e1c04dc4af5b419917005816a9a62a48bf3d5869942e84d45ed923fa96e79a82d50bdd0ec0279a1a6f26b8970d1f98bfec77f6af56f22cad4b0e9a51b8b6eb0ae",
    "e7a18428698333fd89238bde58df2e1314da23b6093b2cf08a8447b8a6b13a9ae8638841d1a1516c6c0eceb1d02ada14dbab2b20bea3dd8bc81b3460c96aba540f776d03dae64a06011532e05c2f49f318d845619dd469f3e6613be530f768b6",
    "3786b0568b2f71544f8be7713d3cea83aa8fe42962b445142aaf8a09ed799affe754221435db13a0c5aefc63ede6a6ec16f7c28a665fa620d3787d6434d642160b8d9305b92f4d3f636377a78106603a28177fd922f08db4f890e1ac372b99ea",
    "ca6820d2e03eec3c6fa7de1919c9242be6d2c41064f197ba15e92ec2a4ce2db0ffbba952efbe094b1113759b7e967518c32027441c8c39aee856f9e4e3c8a5ed9235dd6095856b2af6f8f67b7d1fef8b61757c0d8ffcd57b05a2205003784b0b",
    "0e3422feb9061ee5d70f54f4fb2641bb0462db833da3d65cd40ac772e5f9886eac76c44c6717e829f8dbd5007d846ef5355d49f85927295b5983c21d04cb124177c3a4fc5044a6fc1d8c7e29342d94903f3974e9640e3835ba7ad0d9734afefa",
    "241a3e51bbd43af7e3d759a2b0e037ec91c85ac88511741ae5d1e037ddfda47cc21a9db208cc89a8af4439b64f249add6059fc73c54710a6cbfd7c294c372dcb32c2529ff31549db502e820d25a46addf6853f172a49a1169436fbd694dd05ea",
    "87272adb02daacbf496b625534e822d379da772ffdcc3bc3556855f4a01726ab025709df33ab5c1d45239b8e32cbb46c0dbb9d1fbe0bab0d213d4620948f48101d8d6768eae41322b8181ca92fbabfb200accc830ef70feb3bd9834111344ba3",
    "e9317b9606650838a4c01479caa7145173bdae72469746d82b09ffc684937e26a03e3fb18a35e0e7e6dfbc216178eff98ab30decd80549a9b309add931da935999b5bb906a78fd0062d3cadae99930c7a24709f0597d6eafb50e285926c85a9f",
    "038f9c468cbde5a55d14ae07a5bf65165b9fe860c54d0ee3084b515dc950d66eca0c9c0772fd0f0344288702d7a80506d9e980666153c802c18b9b6e19680feb91f636b4a9ad421ff5d0266f118754fd1907bf898d43c37d4055f1f6f656d3f7",
    "78b60fb482249e17473cb9420a88815d22e2907650dbc8273a2754fc410f2d6b9b9982204a82bd947f96dca5cbc1e0896e83f2be95a5f81781e8154368ecfd40275fc88f1187e57f93cc3d4948b3b7aead683338bb1208651cafa35e0a1c7d31",
    "29ec2e83035cf25d42b8864328ee4dc56d5e7b441fc03a9ece4173def40e87754678cdfaf09a447d7af810538b9e5e7726bcf7aeb042a3642522ac15fab00090db3cda96c30eedf42a7a67edad78274a19848158dc3e88978465315b528ae9c5",
    "e36538a890a04eb1ad7fefe0ad54a26ea008a2afa71f32f65678cda31687c8fac0383167631c40552207c9c66ff6b81b1a58fbf03369867d82705ac54b69f629d5ee176a48429bbd7ea3861367655f43e0cb84b5706a980c0fff5e71394c1f5a",
    "0d59376acea58e3c4b3085839a51e4399b2953612099762bf39ba74b01e1f2002cd448e2b6b09c3ead7a75a914464b6a5807744dce066461859690f2345e2784bf6350c317976fda64bcc651eadc0c2fc2b369575572ab879d25c2780d6c439f",
    "cca1d5d743efb0d6ff048cece957a6d98f0e84ecfae6e73804fd7f28de637235c69d3478e746c7f56a082a2dfb014311d369d50b62b1b87c8bf155ddd4e755bdf085e94c587830a61ec9cbf188dae1b2237a1043f21be03b676423ceafa1fb82",
    "5fe796fc32725d1dfca45424156bb690828a69a359463b4b7d53bc98884fc1b321fdb1c38112fb8c9144501be3a77ee7653c2dfb9a7b7b85083d08bdb221ff4346abaaa8a1d305a1e72b862dd45e6afc0b346d3363fe4e11caed572013dcd2df",
    "aae485bd28280e7951f2b87b66a4e109b5adc6ba8221a91bcc016bae94f30acb3a76fce957cc5cb0fe4f5fb8571cb7223c111245892120ee7603ba2efef549ced9ad1b13c827e48f6f9859015d6c995576a7583e430a008e74a6f7496c41289e",
    "eeb0729b0361cb451621732bc33ac6fb69f1dff0dff79511e485dbfa26a4dea3dca5826595a053415792d16fe6495991e5488fdbd5966f4d102f267f1237e0310df960af54b40dcfa87c733b57d81a4f4f0e5e032781b6ca9699d3eba873e18a",
    "e0458fd4f697f80b6f776db1eb67173dd1bc77e8acbd06d607f9fe2e1c778f210eec4654d6df83a213580fa26fb3fcc12cfab31aebf2f4eaec844c60e49b6c9100cfc107f106092f12a551fa3634b19c9f4bc6f3b96fd27cf33e0d827d632c5d",
    "30ba388d014d44da961195e802595b2c7d1547f602294380d5a86b4351e57ab562bbe46f15a71f522c0969392a7bd0575346a87f73670b942a9964de22d3e2707ee64a5a1a6b8357e9c22e9e0dbe2b587f39194d5d8ab4521e999e886cf354ed",
    "b501fe753e8529a8089bfd2749e84db47ed8c529aaf2cadb769b99ebba73d01f469b28612d1e698d7ad8f1ddd15c7eaab9af99cf1a0b62fdb41885cff8fd3dab8589292d69fcb5d389bb68482720082a52d20eab036c511593e5dddad20527c8",
)


def _blue64():
    rows = [[int(r[i:i + 3], 16) for i in range(0, len(r), 3)] for r in BLUE_NOISE_64]
    return (np.asarray(rows, dtype=np.float64) + 0.5) / 4096.0


ORDERED = {
    "bayer 2x2": _bayer(2),
    "bayer 4x4": _bayer(4),
    "bayer 8x8": _bayer(8),
    "bayer 16x16": _bayer(16),
    "clustered 4x4": (_CLUSTER4 + 0.5) / 16.0,
    "clustered 8x8": (_CLUSTER8 + 0.5) / 64.0,
    "blue noise 64": _blue64(),
    "lines horizontal": (np.arange(4, dtype=np.float64)[:, None].repeat(4, 1) + 0.5) / 4.0,
    "lines vertical": (np.arange(4, dtype=np.float64)[None, :].repeat(4, 0) + 0.5) / 4.0,
    "lines diagonal": ((np.arange(4)[:, None] + np.arange(4)[None, :]) % 4 + 0.5) / 4.0,
    "crosshatch": (np.minimum(np.arange(4)[:, None], np.arange(4)[None, :]).astype(np.float64) + 0.5) / 4.0,
    "checker": (np.array([[0, 1], [1, 0]], dtype=np.float64) + 0.5) / 2.0,
}
NOISE = ["interleaved gradient", "white noise"]
ORDERED_NAMES = list(ORDERED.keys()) + NOISE
SCREENS = ["dot", "line", "cross", "diamond", "square", "ring", "custom shape"]
SCREEN_NAMES = SCREENS

A_THRESHOLD = "threshold (no dither)"
ALGORITHMS = ([A_THRESHOLD] + ["ordered: " + n for n in ORDERED_NAMES]
              + ["halftone: " + n for n in SCREEN_NAMES] + ["diffusion: " + n for n in DIFFUSION_NAMES])

COLOUR_MODES = ["luma -> palette", "colour (palette)", "rgb channels"]
TIME_MODES = ["still", "shift pattern", "reseed noise", "shift + reseed"]


def algo_kind(name):
    """-> ("threshold", None) | ("ordered", key) | ("halftone", key) | ("diffusion", key)."""
    if name == A_THRESHOLD:
        return "threshold", None
    for pre in ("ordered", "halftone", "diffusion"):
        if name.startswith(pre + ": "):
            return pre, name[len(pre) + 2:]
    raise ValueError("unknown algorithm %r" % (name,))


# ----------------------------------------------------------------------------- threshold maps

def _hash_u32(x, y, seed):
    """Deterministic per-pixel hash -> uint32. Mirrored bit for bit by hashU32 in ph_fx_core.js
    (Math.imul + >>> 0 arithmetic)."""
    x = np.asarray(x, dtype=np.uint32)
    y = np.asarray(y, dtype=np.uint32)
    with np.errstate(over="ignore"):
        h = (x * np.uint32(73856093)) ^ (y * np.uint32(19349663)) ^ np.uint32((int(seed) * 83492791) & 0xFFFFFFFF)
        h ^= h >> np.uint32(13)
        h = h * np.uint32(0x5BD1E995)
        h ^= h >> np.uint32(15)
    return h


def noise_map(kind, h, w, seed, offset=(0, 0)):
    """offset shifts the map like an ordered matrix (the 'shift pattern' hook); seed reseeds it."""
    yy = np.arange(h)[:, None] + int(offset[0])
    xx = np.arange(w)[None, :] + int(offset[1])
    if kind == "interleaved gradient":
        # Jimenez 2014; the seed walks the pattern, so a reseed moves it as a whole
        s = int(seed) % 1024
        f = (0.06711056 * (xx + s) + 0.00583715 * (yy + 2 * s)) % 1.0
        return (52.9829189 * f) % 1.0
    if kind == "white noise":
        hh = _hash_u32(np.broadcast_to(xx, (h, w)), np.broadcast_to(yy, (h, w)), seed)
        return (hh & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0
    raise ValueError(kind)


def ordered_map(key, h, w, offset):
    M = ORDERED[key]
    n, m = M.shape
    yy = (np.arange(h)[:, None] + int(offset[0])) % n
    xx = (np.arange(w)[None, :] + int(offset[1])) % m
    return M[yy, xx]


def screen_map(shape, h, w, cell, angle_deg, phase=(0.0, 0.0), tile=None):
    """A continuous halftone screen: threshold in [0,1) from the rotated cell coordinates.
    cell in pixels (of the art grid), angle in degrees, phase in cells (the time hook).
    `tile` (k,k) float in [0,1) is the custom shape (its luma, dark = prints first)."""
    cell = max(float(cell), 1.0)
    a = math.radians(float(angle_deg))
    ca, sa = math.cos(a), math.sin(a)
    yy = np.arange(h, dtype=np.float64)[:, None] + 0.5
    xx = np.arange(w, dtype=np.float64)[None, :] + 0.5
    u = (xx * ca + yy * sa) / cell + float(phase[0])
    v = (-xx * sa + yy * ca) / cell + float(phase[1])
    fu = u - np.floor(u) - 0.5     # cell-local, -0.5 .. 0.5
    fv = v - np.floor(v) - 0.5
    if shape == "dot":
        d = np.sqrt(fu * fu + fv * fv) / 0.70710678
    elif shape == "line":
        d = np.abs(fv) * 2.0
    elif shape == "cross":
        d = np.minimum(np.abs(fu), np.abs(fv)) * 2.0
    elif shape == "diamond":
        d = np.abs(fu) + np.abs(fv)
    elif shape == "square":
        d = np.maximum(np.abs(fu), np.abs(fv)) * 2.0
    elif shape == "ring":
        d = np.abs(np.sqrt(fu * fu + fv * fv) / 0.70710678 - 0.5) * 2.0
    elif shape == "custom shape":
        if tile is None:
            d = np.sqrt(fu * fu + fv * fv) / 0.70710678
        else:
            k = tile.shape[0]
            iy = np.clip(((fv + 0.5) * k).astype(np.int64), 0, k - 1)
            ix = np.clip(((fu + 0.5) * k).astype(np.int64), 0, k - 1)
            d = tile[iy, ix]
    else:
        raise ValueError(shape)
    # threshold strictly inside [0,1): 1.0 would never print, 0.0 always
    return np.clip(d, 0.0, 0.999999)


def tile_from_image(rgb, k=32):
    """The custom shape: an image (h,w,3) float -> (k,k) luma tile, box-averaged, in [0,1]."""
    L = luma(np.asarray(rgb, dtype=np.float64))
    h, w = L.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    L = L[y0:y0 + s, x0:x0 + s]
    k = max(2, min(int(k), s))
    by = s // k
    L = L[:by * k, :by * k].reshape(k, by, k, by).mean(axis=(1, 3))
    return np.clip(L, 0.0, 1.0)


# ----------------------------------------------------------------------------- quantisers

def _levels(v, depth):
    """Nearest of `depth` levels in [0,1] -> (level index int, level value)."""
    d = max(int(depth), 2) - 1
    k = np.clip(np.floor(v * d + 0.5), 0, d)
    return k.astype(np.int64), k / d


def _ordered_levels(v, T, depth, strength):
    """Ordered dither to `depth` levels: k = floor(v*d + t), t = threshold pulled to 0.5 by
    (1 - strength)."""
    d = max(int(depth), 2) - 1
    t = 0.5 + (T - 0.5) * float(strength)
    k = np.clip(np.floor(v * d + t), 0, d)
    return k.astype(np.int64), k / d


class Palette:
    """A palette as uint8 rows plus its Oklab rows; nearest lookups."""

    def __init__(self, pal_u8):
        p = np.asarray(pal_u8, dtype=np.uint8).reshape(-1, 3)
        if len(p) == 0:
            p = parse_hex(HARDWARE["mono (black / white)"])
        self.u8 = p
        self.rgb = p.astype(np.float64) / 255.0
        self.lab = srgb_to_oklab(self.rgb)
        self.n = len(p)
        # mean nearest-neighbour spacing in Oklab: the spread an ordered colour dither needs
        if self.n > 1:
            d = np.sqrt(((self.lab[:, None, :] - self.lab[None, :, :]) ** 2).sum(-1))
            d[np.arange(self.n), np.arange(self.n)] = np.inf
            self.spacing = float(np.mean(d.min(axis=1)))
        else:
            self.spacing = 0.0

    def nearest(self, lab_rows):
        """(m,3) Oklab -> (m,) indices. Chunked so a whole frame fits in memory."""
        rows = np.asarray(lab_rows, dtype=np.float64).reshape(-1, 3)
        out = np.empty(len(rows), dtype=np.int64)
        step = 65536
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            d = ((r[:, None, :] - self.lab[None, :, :]) ** 2).sum(-1)
            out[s:s + step] = np.argmin(d, axis=1)
        return out


def diffuse(buf, taps, div, strength, quant):
    """Wavefront error diffusion over buf (h,w,C) float64 (modified in place).
    quant(vals (m,C)) -> (q (m,C) quantised values, idx (m,) int). Returns (idx (h,w), q (h,w,C))."""
    h, w, C = buf.shape
    # a target (y,x) takes error from (y-dy, x-dx); that source is earlier on the wave iff dx > -K*dy,
    # so K must exceed the widest BACKWARD reach of the lower rows
    K = max([-dx for dy, dx, _ in taps if dy > 0] + [0]) + 1
    idx = np.zeros((h, w), dtype=np.int64)
    qout = np.zeros((h, w, C), dtype=np.float64)
    s = float(strength) / float(div)
    tmax = K * (h - 1) + (w - 1)
    for t in range(tmax + 1):
        y0 = max(0, (t - (w - 1) + K - 1) // K)
        y1 = min(h - 1, t // K)
        if y1 < y0:
            continue
        ys = np.arange(y0, y1 + 1)
        xs = t - K * ys
        vals = buf[ys, xs]
        q, i = quant(vals)
        idx[ys, xs] = i
        qout[ys, xs] = q
        err = (vals - q) * s
        for dy, dx, wt in taps:
            yy = ys + dy
            xx = xs + dx
            ok = (yy < h) & (xx >= 0) & (xx < w)
            if not ok.any():
                continue
            buf[yy[ok], xx[ok]] += err[ok] * wt
    return idx, qout


# ----------------------------------------------------------------------------- the pipeline

DEFAULTS = {
    "algorithm": "ordered: bayer 8x8", "pixel_scale": 1, "depth": 2, "strength": 1.0,
    "colour_mode": "luma -> palette", "palette_source": "mono (black / white)",
    "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0,
    "brightness": 0.0, "contrast": 1.0, "gamma": 1.0,
    "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still",
}
FIELDS = list(DEFAULTS.keys())


def _p(**kw):
    d = dict(DEFAULTS)
    d.update(kw)
    return d


P_CUSTOM = "custom (your settings)"
# A preset is a whole recipe (every field). The browser keeps a copy (web/js/ph_fx.js; the guard
# holds the two equal).
PRESETS = {
    "newspaper halftone": _p(algorithm="halftone: dot", cell_size=6.0, angle=45.0,
                             palette_source="paper and ink"),
    "mac classic (atkinson)": _p(algorithm="diffusion: atkinson", palette_source="mono (black / white)"),
    "game boy (bayer 4x4)": _p(algorithm="ordered: bayer 4x4", palette_source="Game Boy (green)",
                               depth=4, pixel_scale=3),
    "c64 (blue noise, 16)": _p(algorithm="ordered: blue noise 64", colour_mode="colour (palette)",
                               palette_source="C64 (Pepto)", pixel_scale=2, strength=0.8),
    "pico-8 (floyd-steinberg)": _p(algorithm="diffusion: floyd-steinberg", colour_mode="colour (palette)",
                                   palette_source="PICO-8", pixel_scale=2),
    "amber terminal (lines)": _p(algorithm="ordered: lines horizontal", palette_source="amber terminal",
                                 depth=4, pixel_scale=2),
    "duotone poster (stucki)": _p(algorithm="diffusion: stucki", palette_source=P_DUOTONE,
                                  colour_a="#0B1D3A", colour_b="#F2C14E", depth=2),
    "rgb crunch (2 levels)": _p(algorithm="diffusion: jarvis-judice-ninke", colour_mode="rgb channels",
                                depth=2),
    "crt flicker (white noise, loop 12)": _p(algorithm="ordered: white noise", palette_source="green phosphor",
                                             depth=4, time_mode="reseed noise", loop_frames=12),
    "dancing bayer (loop 8)": _p(algorithm="ordered: bayer 8x8", palette_source="mono (black / white)",
                                 time_mode="shift pattern", loop_frames=8),
}
PRESET_NAMES = [P_CUSTOM] + list(PRESETS.keys())


def sanitize(d):
    """Widget values -> a clean settings dict (types coerced, unknown keys dropped, ranges clamped).
    Junk is DROPPED to the default, not guessed."""
    out = dict(DEFAULTS)
    src = d or {}
    for k in FIELDS:
        if k not in src:
            continue
        v = src[k]
        dv = DEFAULTS[k]
        try:
            if isinstance(dv, bool):
                out[k] = bool(v)
            elif isinstance(dv, int):
                out[k] = int(round(float(v)))
            elif isinstance(dv, float):
                out[k] = float(v)
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    if out["algorithm"] not in ALGORITHMS:
        out["algorithm"] = DEFAULTS["algorithm"]
    if out["colour_mode"] not in COLOUR_MODES:
        out["colour_mode"] = DEFAULTS["colour_mode"]
    if out["palette_source"] not in PALETTE_SOURCES:
        out["palette_source"] = DEFAULTS["palette_source"]
    if out["time_mode"] not in TIME_MODES:
        out["time_mode"] = DEFAULTS["time_mode"]
    out["pixel_scale"] = int(min(max(out["pixel_scale"], 1), 64))
    out["depth"] = int(min(max(out["depth"], 2), 64))
    out["colors"] = int(min(max(out["colors"], 2), 256))
    out["strength"] = float(min(max(out["strength"], 0.0), 1.0))
    out["cell_size"] = float(min(max(out["cell_size"], 1.0), 256.0))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


def frame_phase(st, frame):
    """(pattern offset (dy,dx), noise seed, screen phase (u,v)) for a frame index. Everything
    depends on frame only through frame mod loop_frames (loop_frames 0 = free-running)."""
    n = int(st.get("loop_frames", 0))
    f = int(frame) % n if n > 0 else int(frame)
    mode = st.get("time_mode", "still")
    shift = mode in ("shift pattern", "shift + reseed")
    reseed = mode in ("reseed noise", "shift + reseed")
    off = (f, (2 * f) % 7) if shift else (0, 0)       # a different stride per axis: no diagonal crawl
    seed = int(st.get("pattern_seed", 0)) + (f if reseed else 0)
    if shift and n > 0:
        ph = (f / float(n), 0.0)                         # one full cell per loop -> seamless
    elif shift:
        ph = (f * 0.125, 0.0)
    else:
        ph = (0.0, 0.0)
    return off, seed, ph


def pre_grade(rgb, brightness, contrast, gamma):
    x = np.asarray(rgb, dtype=np.float64)
    x = (x - 0.5) * float(contrast) + 0.5 + float(brightness)
    x = np.clip(x, 0.0, 1.0)
    g = float(gamma)
    if abs(g - 1.0) > 1e-9:
        x = x ** (1.0 / max(g, 1e-6))
    return x


def box_down(x, s):
    """(h,w,C) -> (h//s, w//s, C) box average; the ragged edge is dropped."""
    s = int(s)
    if s <= 1:
        return np.asarray(x, dtype=np.float64)
    h, w = x.shape[0] // s, x.shape[1] // s
    if h < 1 or w < 1:
        return np.asarray(x, dtype=np.float64)
    return x[:h * s, :w * s].reshape(h, s, w, s, -1).mean(axis=(1, 3))


def nearest_up(x, s, H, W):
    """(h,w,C) -> (H,W,C): each art pixel repeated s times; the ragged edge repeats the last row."""
    s = int(s)
    if s <= 1 and x.shape[0] == H and x.shape[1] == W:
        return x
    y = np.minimum(np.arange(H) // s, x.shape[0] - 1)
    xx = np.minimum(np.arange(W) // s, x.shape[1] - 1)
    return x[y[:, None], xx[None, :]]


def threshold_map(st, h, w, frame, tile=None):
    kind, key = algo_kind(st["algorithm"])
    off, seed, ph = frame_phase(st, frame)
    if kind == "ordered":
        if key in NOISE:
            return noise_map(key, h, w, seed, off)
        return ordered_map(key, h, w, off)
    if kind == "halftone":
        return screen_map(key, h, w, st["cell_size"], st["angle"], ph, tile)
    return None


def palette_level_index(k, depth, n, shift):
    """Level k (0..depth-1) -> palette row: the depth ramp laid over the n colours, then cycled
    by `shift` (the palette_shift widget, the hook for palette cycling)."""
    d = max(int(depth), 2) - 1
    if n <= 1:
        return np.zeros_like(k)
    i = np.floor(k.astype(np.float64) * (n - 1) / d + 0.5).astype(np.int64)
    return (i + int(shift)) % n


def render(rgb, st, pal_u8=None, frame=0, tile=None):
    """One frame. rgb (H,W,3) float32/64 in 0..1 -> (out (H,W,3) float32, info dict).
    pal_u8: the resolved palette rows (resolve_palette) for the palette modes."""
    st = dict(DEFAULTS, **(st or {}))
    H, W = int(rgb.shape[0]), int(rgb.shape[1])
    x = pre_grade(rgb, st["brightness"], st["contrast"], st["gamma"])
    s = int(st["pixel_scale"])
    x = box_down(x, s)
    h, w = x.shape[0], x.shape[1]
    kind, key = algo_kind(st["algorithm"])
    mode = st["colour_mode"]
    depth = int(st["depth"])
    strength = float(st["strength"])
    T = threshold_map(st, h, w, frame, tile)
    info = {"grid": (h, w), "kind": kind, "key": key, "mode": mode}

    if mode == "rgb channels":
        if kind == "diffusion":
            taps, div = DIFFUSION[key]
            buf = np.array(x, dtype=np.float64, copy=True)

            def q3(vals):
                k, v = _levels(np.clip(vals, 0, 1), depth)
                return v, k[:, 0]
            _, q = diffuse(buf, taps, div, strength, q3)
            out = q
        elif T is not None:
            _, out = _ordered_levels(x, T[..., None], depth, strength)
        else:
            _, out = _levels(x, depth)
        info["colours"] = depth ** 3
        return nearest_up(out, s, H, W).astype(np.float32), info

    pal = Palette(pal_u8 if pal_u8 is not None else parse_hex(HARDWARE["mono (black / white)"]))
    info["palette"] = pal.n

    if mode == "luma -> palette":
        L = luma(x)[..., None]
        if kind == "diffusion":
            taps, div = DIFFUSION[key]
            buf = np.array(L, dtype=np.float64, copy=True)

            def q1(vals):
                k, v = _levels(np.clip(vals, 0, 1), depth)
                return v, k[:, 0]
            k, _ = diffuse(buf, taps, div, strength, q1)
        elif T is not None:
            k, _ = _ordered_levels(L[..., 0], T, depth, strength)
        else:
            k, _ = _levels(L[..., 0], depth)
        rows = palette_level_index(k, depth, pal.n, st["palette_shift"])
        out = pal.rgb[rows]
        info["levels"] = depth
        return nearest_up(out, s, H, W).astype(np.float32), info

    # colour (palette): nearest in Oklab; the dither spreads in Oklab
    lab = srgb_to_oklab(x)
    if kind == "diffusion":
        taps, div = DIFFUSION[key]
        buf = np.array(lab, dtype=np.float64, copy=True)

        def qc(vals):
            i = pal.nearest(vals)
            return pal.lab[i], i
        idx, _ = diffuse(buf, taps, div, strength, qc)
    elif T is not None:
        # threshold spread: push the colour along its luma axis by the palette spacing
        amp = (T - 0.5) * strength * pal.spacing
        lab2 = lab.copy()
        lab2[..., 0] = lab[..., 0] + amp
        idx = pal.nearest(lab2.reshape(-1, 3)).reshape(h, w)
    else:
        idx = pal.nearest(lab.reshape(-1, 3)).reshape(h, w)
    idx = (idx + int(st["palette_shift"])) % pal.n
    out = pal.rgb[idx]
    return nearest_up(out, s, H, W).astype(np.float32), info


# ----------------------------------------------------------------------------- palette resolution

def _kmeans(rgb_rows, k, iters=12, seed=1230):
    """Small k-means in Oklab over (m,3) sRGB rows -> (k,3) uint8 (no scipy)."""
    rows = np.asarray(rgb_rows, dtype=np.float64).reshape(-1, 3)
    if len(rows) > 20000:
        rng = np.random.default_rng(seed)
        rows = rows[rng.choice(len(rows), 20000, replace=False)]
    lab = srgb_to_oklab(rows)
    k = max(2, min(int(k), len(lab)))
    # deterministic seeding: spread along luma
    order = np.argsort(lab[:, 0], kind="stable")
    cent = lab[order[np.linspace(0, len(order) - 1, k).astype(int)]].copy()
    for _ in range(iters):
        d = ((lab[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        a = np.argmin(d, axis=1)
        for j in range(k):
            m = a == j
            if m.any():
                cent[j] = lab[m].mean(axis=0)
    # back to sRGB via nearest member colour (keeps the colours real)
    out = []
    for j in range(k):
        d = ((lab - cent[j]) ** 2).sum(-1)
        out.append(rows[np.argmin(d)])
    pal = (np.asarray(out) * 255.0 + 0.5).astype(np.uint8)
    return sort_by_luma(np.unique(pal, axis=0))


def resolve_palette(st, rgb_first=None, wired=None):
    """-> (pal_u8 (n,3) sorted by luma, source label). A wired PLS_PALETTE wins; then the source
    widget. Duotone takes colour_a -> colour_b; 'from image' k-means the first frame."""
    if wired is not None:
        rows = None
        if isinstance(wired, dict):
            rows = wired.get("colors") or wired.get("rgb") or wired.get("palette")
            if rows is None and "hex" in wired:
                rows = parse_hex(wired["hex"])
        elif isinstance(wired, (list, tuple, np.ndarray)):
            rows = wired
        if rows is not None:
            p = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
            if p.size and p.max() <= 1.0:
                p = p * 255.0
            p = np.clip(p + 0.5, 0, 255).astype(np.uint8)
            if len(p) >= 1:
                return sort_by_luma(p), "wired palette (%d)" % len(p)
    src = st.get("palette_source", DEFAULTS["palette_source"])
    if src == P_DUOTONE:
        a = parse_hex(st.get("colour_a", DEFAULTS["colour_a"]))
        b = parse_hex(st.get("colour_b", DEFAULTS["colour_b"]))
        if len(a) == 0:
            a = parse_hex(DEFAULTS["colour_a"])
        if len(b) == 0:
            b = parse_hex(DEFAULTS["colour_b"])
        return np.concatenate([a[:1], b[:1]]), "duotone"
    if src == P_IMAGE:
        if rgb_first is None:
            return parse_hex(HARDWARE["mono (black / white)"]), "from image (no picture: mono)"
        return _kmeans(np.asarray(rgb_first).reshape(-1, 3), st.get("colors", 8)), "from image"
    return sort_by_luma(parse_hex(HARDWARE.get(src, HARDWARE["mono (black / white)"]))), src


def hex_list(pal_u8):
    return " ".join("#%02X%02X%02X" % tuple(int(v) for v in c) for c in np.asarray(pal_u8).reshape(-1, 3))


# ============================================================================= E2 (v1231): time
# Parameter tracks (PH_TRACK), easing, and the temporal fields of FX Temporal. Mirrored op for op in
# web/js/ph_fx_core.js.

TRACK_PARAMS = ["pixel_scale", "depth", "strength", "palette_shift", "brightness", "contrast", "gamma",
                "cell_size", "angle", "pattern_seed",
                "amount", "scale", "speed", "density"]
EASES = ["linear", "ease in", "ease out", "ease in-out", "hold", "ping-pong", "wrap"]
INT_PARAMS = {"pixel_scale", "depth", "palette_shift", "pattern_seed"}


def ease_u(u, ease):
    """u in [0,1] -> eased share in [0,1]."""
    u = min(max(float(u), 0.0), 1.0)
    if ease == "linear" or ease == "wrap":
        return u
    if ease == "ease in":
        return u * u
    if ease == "ease out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if ease == "ease in-out":
        return u * u * (3.0 - 2.0 * u)
    if ease == "hold":
        return 0.0 if u < 0.5 else 1.0
    if ease == "ping-pong":
        return 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
    raise ValueError(ease)


def track_values(n, a, b, ease):
    """n frames from a to b. linear/ease*/hold reach b on the last frame; ping-pong goes there and back
    (frame n == frame 0); wrap runs a -> b exclusive (frame n == frame 0: palette cycling)."""
    n = max(int(n), 1)
    a, b = float(a), float(b)
    out = []
    for t in range(n):
        if ease in ("ping-pong", "wrap"):
            u = t / float(n)
        else:
            u = t / float(n - 1) if n > 1 else 0.0
        out.append(a + (b - a) * ease_u(u, ease))
    return out


def make_tracks(n, slots):
    """slots: [(param, from, to, ease), ...] -> PH_TRACK dict {"frames": n, "tracks": {param: [values]}}."""
    tr = {}
    for param, a, b, ease in slots:
        if not param or param == "none" or param not in TRACK_PARAMS:
            continue
        if ease not in EASES:
            ease = "linear"
        tr[param] = track_values(n, a, b, ease)
    return {"frames": max(int(n), 1), "tracks": tr}


def apply_tracks(st, tracks, frame):
    """st for one frame: every tracked param takes its value at frame (mod the track length)."""
    if not tracks or not isinstance(tracks, dict) or not tracks.get("tracks"):
        return st
    n = max(int(tracks.get("frames", 1)), 1)
    out = dict(st)
    for param, vals in tracks["tracks"].items():
        if param not in out or not vals:
            continue
        v = float(vals[int(frame) % min(n, len(vals))])
        out[param] = int(round(v)) if param in INT_PARAMS else v
    return out


# ----------------------------------------------------------------------------- value noise (loopable)

def _lattice(ix, iy, seed):
    """Lattice hash -> float in [0,1). Same hash as the white-noise map."""
    return (_hash_u32(ix, iy, seed) & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0


def value_noise(h, w, scale, ox, oy, seed):
    """Smooth value noise (h,w) in [0,1): bilinear with smoothstep over a lattice of `scale` px, the
    lattice shifted by (ox, oy) px (fractional)."""
    scale = max(float(scale), 1.0)
    yy = (np.arange(h, dtype=np.float64)[:, None] + float(oy)) / scale
    xx = (np.arange(w, dtype=np.float64)[None, :] + float(ox)) / scale
    x0 = np.floor(xx)
    y0 = np.floor(yy)
    fx = xx - x0
    fy = yy - y0
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    x0 = x0.astype(np.int64) + 4096          # keep the lattice coordinates positive for the hash
    y0 = y0.astype(np.int64) + 4096
    x0b = np.broadcast_to(x0, (h, w))
    y0b = np.broadcast_to(y0, (h, w))
    a = _lattice(x0b, y0b, seed)
    b = _lattice(x0b + 1, y0b, seed)
    c = _lattice(x0b, y0b + 1, seed)
    d = _lattice(x0b + 1, y0b + 1, seed)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def loop_noise(h, w, scale, speed, frame, n, seed):
    """Drifting value noise that loops: slice A drifts with time, slice B is the same noise one loop
    earlier; the blend (1-u)*A + u*B is seamless at frame n == frame 0. n == 0: free drift."""
    f = float(frame)
    if n > 0:
        f = f % n
        u = f / float(n)
        A = value_noise(h, w, scale, speed * f, speed * 0.37 * f, seed)
        B = value_noise(h, w, scale, speed * (f - n), speed * 0.37 * (f - n), seed)
        return A * (1.0 - u) + B * u
    return value_noise(h, w, scale, speed * f, speed * 0.37 * f, seed)


# ----------------------------------------------------------------------------- temporal fields

PATTERNS = ["grain", "static", "sparkle", "scanroll", "flicker", "breathe", "drift", "turbulence"]
T_MODES = ["add", "multiply"]
T_DEFAULTS = {
    "pattern": "turbulence", "amount": 0.25, "scale": 24.0, "speed": 2.0, "density": 0.05,
    "loop_frames": 12, "pattern_seed": 0, "mode": "add",
}
T_FIELDS = list(T_DEFAULTS.keys())


def temporal_field(st, h, w, frame):
    """The field (h,w) in [-1,1] for one frame. Everything depends on frame only through frame mod
    loop_frames (0 = free-running)."""
    st = dict(T_DEFAULTS, **(st or {}))
    n = int(st["loop_frames"])
    f = int(frame) % n if n > 0 else int(frame)
    pat = st["pattern"]
    seed = int(st["pattern_seed"])
    scale = max(float(st["scale"]), 1.0)
    speed = float(st["speed"])
    if pat == "grain":
        return noise_map("white noise", h, w, seed + f) * 2.0 - 1.0
    if pat == "static":
        s = max(int(round(scale / 4.0)), 1)                  # coarse cells: a quarter of the scale
        hh, ww = (h + s - 1) // s, (w + s - 1) // s
        coarse = noise_map("white noise", hh, ww, seed + f) * 2.0 - 1.0
        return nearest_up(coarse[..., None], s, h, w)[..., 0]
    if pat == "sparkle":
        r = noise_map("white noise", h, w, seed + f)
        return (r < float(st["density"])).astype(np.float64)
    if pat == "scanroll":
        # a dark band rolling down, `scale` px tall, one full pass per loop (free: `speed` px/frame)
        yy = np.arange(h, dtype=np.float64)[:, None]
        if n > 0:
            pos = (f / float(n)) * (h + scale)
        else:
            pos = speed * f
        d = (yy - pos + scale) % (h + scale) - scale
        band = np.clip(1.0 - np.abs(d) / max(scale * 0.5, 1.0), 0.0, 1.0)
        return -np.broadcast_to(band, (h, w))
    if pat == "flicker":
        # global, per-frame: a hash of the frame -> [-1,1]
        v = float((_hash_u32(np.uint32(f + 7), np.uint32(11), seed) & np.uint32(0xFFFFFF))) / 16777216.0
        return np.full((h, w), v * 2.0 - 1.0)
    if pat == "breathe":
        ph = (f / float(n)) if n > 0 else (f * speed / 60.0)
        return np.full((h, w), math.sin(2.0 * math.pi * ph))
    if pat == "drift":
        return loop_noise(h, w, scale, speed, f, n, seed) * 2.0 - 1.0
    if pat == "turbulence":
        acc = np.zeros((h, w))
        amp, tot, sc, sp = 1.0, 0.0, scale, speed
        for o in range(3):
            acc += loop_noise(h, w, sc, sp, f, n, seed + 101 * o) * amp
            tot += amp
            amp *= 0.5
            sc = max(sc * 0.5, 1.0)
            sp *= 1.7
        return (acc / tot) * 2.0 - 1.0
    raise ValueError(pat)


def temporal_render(rgb, st, frame=0):
    """One frame: rgb (H,W,3) 0..1 -> (out float32, field). add: luma offset by amount*field;
    multiply: exposure by (1 + amount*field)."""
    st = dict(T_DEFAULTS, **(st or {}))
    x = np.asarray(rgb, dtype=np.float64)
    H, W = x.shape[0], x.shape[1]
    F = temporal_field(st, H, W, frame)
    a = float(st["amount"])
    if st["mode"] == "multiply":
        out = x * (1.0 + a * F)[..., None]
    else:
        out = x + (a * F)[..., None]
    return np.clip(out, 0.0, 1.0), F      # float64; the node casts to float32


T_PRESETS = {
    "film grain": dict(T_DEFAULTS, pattern="grain", amount=0.08, loop_frames=0),
    "tv static": dict(T_DEFAULTS, pattern="static", amount=0.35, scale=16.0, loop_frames=0),
    "crt scanroll (loop 24)": dict(T_DEFAULTS, pattern="scanroll", amount=0.35, scale=90.0, loop_frames=24),
    "candle flicker (loop 16)": dict(T_DEFAULTS, pattern="flicker", amount=0.12, mode="multiply", loop_frames=16),
    "breathe (loop 48)": dict(T_DEFAULTS, pattern="breathe", amount=0.15, mode="multiply", loop_frames=48),
    "dancing dither (loop 12)": dict(T_DEFAULTS, pattern="turbulence", amount=0.3, scale=28.0, speed=2.5, loop_frames=12),
    "slow drift (loop 36)": dict(T_DEFAULTS, pattern="drift", amount=0.2, scale=64.0, speed=1.0, loop_frames=36),
    "sparkle (loop 8)": dict(T_DEFAULTS, pattern="sparkle", amount=0.6, density=0.02, loop_frames=8),
}
T_PRESET_NAMES = [P_CUSTOM] + list(T_PRESETS.keys())


def t_sanitize(d):
    out = dict(T_DEFAULTS)
    src = d or {}
    for k in T_FIELDS:
        if k not in src:
            continue
        v = src[k]
        dv = T_DEFAULTS[k]
        try:
            if isinstance(dv, int):
                out[k] = int(round(float(v)))
            elif isinstance(dv, float):
                out[k] = float(v)
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    if out["pattern"] not in PATTERNS:
        out["pattern"] = T_DEFAULTS["pattern"]
    if out["mode"] not in T_MODES:
        out["mode"] = T_DEFAULTS["mode"]
    out["amount"] = float(min(max(out["amount"], 0.0), 2.0))
    out["scale"] = float(min(max(out["scale"], 1.0), 1024.0))
    out["density"] = float(min(max(out["density"], 0.0), 1.0))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


# ============================================================================= E3 (v1232): the look
# FX Look: a fixed chain of look stages, every stage off at amount 0. Mirrored op for op in
# web/js/ph_fx_core.js (prefix sums for the blurs, so the floating-point order is the same).

L_DEFAULTS = {
    "gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6",
    "glow_threshold": 0.6, "glow_radius": 12.0, "glow_amount": 0.0, "halation": 0.0,
    "aberration": 0.0, "aberration_mode": "radial", "aberration_angle": 0.0,
    "bleed": 0.0, "tracking": 0.0,
    "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0,
    "grain": 0.0, "grain_size": 1.0, "vignette": 0.0,
    "loop_frames": 0, "pattern_seed": 0,
}
L_FIELDS = list(L_DEFAULTS.keys())
ABERRATION_MODES = ["radial", "linear"]
L_NUMERIC = ["gradient_amount", "glow_threshold", "glow_radius", "glow_amount", "halation", "aberration",
             "aberration_angle", "bleed", "tracking", "scanlines", "scanline_period", "mask", "grain",
             "grain_size", "vignette"]


def l_sanitize(d):
    out = dict(L_DEFAULTS)
    src = d or {}
    for k in L_FIELDS:
        if k not in src:
            continue
        v = src[k]
        dv = L_DEFAULTS[k]
        try:
            if isinstance(dv, int):
                out[k] = int(round(float(v)))
            elif isinstance(dv, float):
                out[k] = float(v)
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    if out["aberration_mode"] not in ABERRATION_MODES:
        out["aberration_mode"] = L_DEFAULTS["aberration_mode"]
    for k in ("gradient_amount", "glow_threshold", "glow_amount", "halation", "bleed", "tracking", "scanlines",
              "mask", "grain", "vignette"):
        out[k] = float(min(max(out[k], 0.0), 1.0))
    out["glow_radius"] = float(min(max(out["glow_radius"], 0.0), 128.0))
    out["aberration"] = float(min(max(out["aberration"], 0.0), 64.0))
    out["scanline_period"] = float(min(max(out["scanline_period"], 1.0), 64.0))
    out["grain_size"] = float(min(max(out["grain_size"], 1.0), 16.0))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


def _rnd(v):
    """Half-up rounding (Math.round in JS); python's round() is banker's."""
    return int(math.floor(float(v) + 0.5))


def box_blur_1d(x, r, axis):
    """Box blur of radius r (int) along axis with replicated edges, via prefix sums -- sequential
    sums, the same order the JS mirror uses."""
    r = int(r)
    if r <= 0:
        return x
    n = x.shape[axis]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    xp = np.pad(x, pad, mode="edge")
    s = np.cumsum(xp, axis=axis)
    zero = np.zeros_like(np.take(s, [0], axis=axis))
    s = np.concatenate([zero, s], axis=axis)
    hi = np.take(s, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(s, np.arange(0, n), axis=axis)
    return (hi - lo) / float(2 * r + 1)


def blur(x, radius):
    """Three box passes (about gaussian) of radius radius/2 each, both axes."""
    r = _rnd(float(radius) * 0.5)
    if r <= 0:
        return x
    for _ in range(3):
        x = box_blur_1d(x, r, 0)
        x = box_blur_1d(x, r, 1)
    return x


def _bilinear(img, yy, xx):
    """Sample img (h,w,C) at float positions (h,w) arrays, replicated edges."""
    h, w = img.shape[0], img.shape[1]
    x0 = np.floor(xx)
    y0 = np.floor(yy)
    fx = (xx - x0)[..., None]
    fy = (yy - y0)[..., None]
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    a = img[y0, x0]
    b = img[y0, x1]
    c = img[y1, x0]
    d = img[y1, x1]
    top = a + (b - a) * fx
    return top + ((c + (d - c) * fx) - top) * fy


def look_render(rgb, st, frame=0):
    """One frame of FX Look: rgb (H,W,3) 0..1 -> float64 (H,W,3) 0..1."""
    st = dict(L_DEFAULTS, **(st or {}))
    x = np.asarray(rgb, dtype=np.float64)
    H, W = x.shape[0], x.shape[1]
    n = int(st["loop_frames"])
    f = int(frame) % n if n > 0 else int(frame)
    seed = int(st["pattern_seed"])
    yy = np.arange(H, dtype=np.float64)[:, None]
    xx = np.arange(W, dtype=np.float64)[None, :]

    # 1 gradient map: luma onto colour_a -> colour_b, mixed by amount
    ga = float(st["gradient_amount"])
    if ga > 0.0:
        a = parse_hex(st["colour_a"])
        b = parse_hex(st["colour_b"])
        a = (a[0] if len(a) else parse_hex(L_DEFAULTS["colour_a"])[0]).astype(np.float64) / 255.0
        b = (b[0] if len(b) else parse_hex(L_DEFAULTS["colour_b"])[0]).astype(np.float64) / 255.0
        L = luma(x)[..., None]
        g = a[None, None, :] + (b - a)[None, None, :] * L
        x = x + (g - x) * ga

    # 2 glow / halation: the bright part, blurred, added back (halation tints it towards red)
    gl = float(st["glow_amount"])
    if gl > 0.0:
        thr = float(st["glow_threshold"])
        L = luma(x)
        bright = np.clip((L - thr) / max(1.0 - thr, 1e-6), 0.0, 1.0)[..., None]
        src = x * bright
        bl = blur(src, st["glow_radius"])
        hal = float(st["halation"])
        tint = np.array([1.0, 1.0 - 0.55 * hal, 1.0 - 0.8 * hal])[None, None, :]
        x = np.clip(x + bl * tint * gl, 0.0, 1.0)

    # 3 chromatic aberration: red one way, blue the other (radial: away from the centre)
    ab = float(st["aberration"])
    if ab > 0.0:
        if st["aberration_mode"] == "linear":
            ang = math.radians(float(st["aberration_angle"]))
            dx = np.full((H, W), math.cos(ang) * ab)
            dy = np.full((H, W), math.sin(ang) * ab)
        else:
            cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
            rr = max(math.sqrt(cx * cx + cy * cy), 1.0)
            dx = np.broadcast_to((xx - cx) / rr * ab, (H, W))
            dy = np.broadcast_to((yy - cy) / rr * ab, (H, W))
        Y = np.broadcast_to(yy, (H, W))
        X = np.broadcast_to(xx, (H, W))
        r = _bilinear(x[..., 0:1], Y - dy, X - dx)[..., 0]
        b = _bilinear(x[..., 2:3], Y + dy, X + dx)[..., 0]
        x = np.stack([r, x[..., 1], b], axis=-1)

    # 4 VHS: chroma bleed (the colour smeared sideways), a tracking band rolling through
    bd = float(st["bleed"])
    if bd > 0.0:
        L = luma(x)[..., None]
        chroma = x - L
        chroma = box_blur_1d(chroma, _rnd(bd * 24.0), 1)
        x = np.clip(L + chroma, 0.0, 1.0)
    tk = float(st["tracking"])
    if tk > 0.0:
        band = max(H * 0.06, 4.0)
        pos = ((f / float(n)) if n > 0 else (f * 0.03)) % 1.0
        centre = pos * (H + 2 * band) - band
        dist = np.abs(yy - centre)
        w_ = np.clip(1.0 - dist / band, 0.0, 1.0)                         # (H,1)
        rows = np.arange(H)
        jit = (_hash_u32(rows, np.full(H, f + 1), seed) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
        shift = np.floor((jit * 2.0 - 1.0) * tk * 24.0 * w_[:, 0] + 0.5).astype(np.int64)
        shifted = np.empty_like(x)
        for yv in range(H):
            s_ = int(shift[yv])
            if s_ == 0:
                shifted[yv] = x[yv]
            else:
                shifted[yv] = np.roll(x[yv], s_, axis=0)
        noise = (_hash_u32(np.broadcast_to(xx.astype(np.int64), (H, W)), np.broadcast_to(yy.astype(np.int64), (H, W)),
                           seed + 7 + f) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
        x = np.clip(shifted + (noise[..., None] - 0.5) * tk * 0.6 * w_[..., None] + w_[..., None] * tk * 0.15, 0.0, 1.0)

    # 5 CRT: scanlines and an aperture mask (RGB triads), brightness kept by a small lift
    sc = float(st["scanlines"])
    if sc > 0.0:
        per = max(float(st["scanline_period"]), 1.0)
        line = 0.5 + 0.5 * np.cos(2.0 * math.pi * yy / per)               # (H,1) 1 = dark line
        x = np.clip(x * (1.0 - sc * 0.6 * line)[..., None] * (1.0 + sc * 0.25), 0.0, 1.0)
    mk = float(st["mask"])
    if mk > 0.0:
        col = (np.arange(W) % 3)
        m = np.ones((W, 3))
        for c in range(3):
            m[:, c] = np.where(col == c, 1.0, 1.0 - mk * 0.5)
        x = np.clip(x * m[None, :, :] * (1.0 + mk * 0.2), 0.0, 1.0)

    # 6 grain: luma noise, cell = grain_size px, new every frame (loops with loop_frames)
    gr = float(st["grain"])
    if gr > 0.0:
        s_ = max(_rnd(st["grain_size"]), 1)
        hh, ww = (H + s_ - 1) // s_, (W + s_ - 1) // s_
        nz = noise_map("white noise", hh, ww, seed + 101 + f)
        nz = nearest_up(nz[..., None], s_, H, W)
        x = np.clip(x + (nz - 0.5) * gr * 0.5, 0.0, 1.0)

    # 7 vignette
    vg = float(st["vignette"])
    if vg > 0.0:
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
        rr = max(math.sqrt(cx * cx + cy * cy), 1.0)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rr                 # (H,W) 0 centre .. 1 corner
        fall = 1.0 - vg * np.clip(d - 0.35, 0.0, 1.0) / 0.65
        x = np.clip(x * fall[..., None], 0.0, 1.0)
    return np.clip(x, 0.0, 1.0)


L_PRESETS = {
    "crt monitor": dict(L_DEFAULTS, scanlines=0.7, scanline_period=3.0, mask=0.5, glow_threshold=0.7,
                        glow_radius=10.0, glow_amount=0.35, vignette=0.35, aberration=1.0),
    "vhs tape (loop 48)": dict(L_DEFAULTS, bleed=0.5, tracking=0.5, grain=0.25, grain_size=2.0, aberration=1.5,
                               aberration_mode="linear", vignette=0.2, loop_frames=48),
    "dreamy halation": dict(L_DEFAULTS, glow_threshold=0.5, glow_radius=40.0, glow_amount=0.6, halation=0.7,
                            vignette=0.25),
    "anaglyph split": dict(L_DEFAULTS, aberration=6.0, aberration_mode="linear", aberration_angle=0.0),
    "old print (sepia map)": dict(L_DEFAULTS, gradient_amount=0.85, colour_a="#2B1D0E", colour_b="#F2E6C9",
                                  grain=0.2, grain_size=1.0, vignette=0.4),
    "neon glow": dict(L_DEFAULTS, glow_threshold=0.75, glow_radius=24.0, glow_amount=0.9, aberration=2.0),
    "film grain (loop 24)": dict(L_DEFAULTS, grain=0.3, grain_size=1.0, vignette=0.15, loop_frames=24),
}
L_PRESET_NAMES = [P_CUSTOM] + list(L_PRESETS.keys())
TRACK_PARAMS = TRACK_PARAMS + L_NUMERIC

# 8x8 DCT-II basis (orthonormal), literal so python and JS share the bits
DCT_C = (
    (0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738),
    (0.4903926402016152, 0.4157348061512726, 0.27778511650980114, 0.09754516100806417, -0.0975451610080641, -0.277785116509801, -0.4157348061512727, -0.4903926402016152),
    (0.46193976625564337, 0.19134171618254492, -0.19134171618254486, -0.46193976625564337, -0.4619397662556434, -0.19134171618254517, 0.191341716182545, 0.46193976625564326),
    (0.4157348061512726, -0.0975451610080641, -0.4903926402016152, -0.2777851165098011, 0.2777851165098009, 0.4903926402016152, 0.09754516100806439, -0.41573480615127256),
    (0.3535533905932738, -0.35355339059327373, -0.35355339059327384, 0.3535533905932737, 0.35355339059327384, -0.35355339059327334, -0.35355339059327356, 0.3535533905932733),
    (0.27778511650980114, -0.4903926402016152, 0.09754516100806415, 0.41573480615127273, -0.41573480615127256, -0.09754516100806401, 0.4903926402016153, -0.27778511650980076),
    (0.19134171618254492, -0.4619397662556434, 0.46193976625564326, -0.19134171618254495, -0.19134171618254528, 0.46193976625564337, -0.4619397662556432, 0.19134171618254478),
    (0.09754516100806417, -0.2777851165098011, 0.41573480615127273, -0.4903926402016153, 0.4903926402016152, -0.4157348061512725, 0.27778511650980076, -0.09754516100806429),
)


# ============================================================================= E4 (v1233): the glitch
# FX Glitch: a fixed chain of damage, every stage off at 0. Mirrored op for op in web/js/ph_fx_core.js.
# Trigonometry in the per-pixel paths goes through _psin (a polynomial) so both runtimes compute the same
# bits; the DCT uses the literal table DCT_C and sums its eight terms in a fixed order.

G_DEFAULTS = {
    "warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0,
    "jpeg_amount": 0.0, "jpeg_quality": 20.0,
    "block_amount": 0.0, "block_size": 16,
    "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal",
    "wave_amount": 0.0, "wave_period": 48.0,
    "slice_amount": 0.0, "slice_height": 12,
    "band_amount": 0.0,
    "ascii_amount": 0.0, "ascii_cell": 8,
    "loop_frames": 0, "pattern_seed": 0,
}
G_FIELDS = list(G_DEFAULTS.keys())
WARP_MODES = ["wave", "ripple", "twirl"]
SORT_DIRECTIONS = ["horizontal", "vertical"]
G_NUMERIC = ["warp_amount", "warp_scale", "jpeg_amount", "jpeg_quality", "block_amount", "block_size", "sort_amount",
             "sort_threshold", "wave_amount", "wave_period", "slice_amount", "slice_height", "band_amount",
             "ascii_amount", "ascii_cell"]
G_INT = {"block_size", "slice_height", "ascii_cell"}
TRACK_PARAMS = TRACK_PARAMS + G_NUMERIC
INT_PARAMS = INT_PARAMS | G_INT

_TWO_PI = 6.283185307179586
_PI = 3.141592653589793

# the standard JPEG luminance quantisation table
JPEG_Q = (
    (16, 11, 10, 16, 24, 40, 51, 61), (12, 12, 14, 19, 26, 58, 60, 55), (14, 13, 16, 24, 40, 57, 69, 56),
    (14, 17, 22, 29, 51, 87, 80, 62), (18, 22, 37, 56, 68, 109, 103, 77), (24, 35, 55, 64, 81, 104, 113, 92),
    (49, 64, 78, 87, 103, 121, 120, 101), (72, 92, 95, 98, 112, 100, 103, 99))

# 5x7 glyphs of the ascii ramp, dark to light: ' ' . : - = + * # % @
ASCII_RAMP = (
    ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    ("00000", "00000", "00000", "00000", "00000", "00100", "00000"),
    ("00000", "00100", "00000", "00000", "00000", "00100", "00000"),
    ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ("00000", "10101", "01110", "11111", "01110", "10101", "00000"),
    ("01010", "01010", "11111", "01010", "11111", "01010", "01010"),
    ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    ("01110", "10001", "10111", "10101", "10111", "10000", "01110"),
)


def _psin(x):
    """sin by range reduction + a degree-15 Taylor polynomial -- the same ops in numpy and JS."""
    x = np.asarray(x, dtype=np.float64)
    r = x - _TWO_PI * np.floor((x + _PI) / _TWO_PI)
    r2 = r * r
    return r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0
                 + r2 * (1.0 / 6227020800.0 + r2 * (-1.0 / 1307674368000.0))))))))


def _pcos(x):
    return _psin(np.asarray(x, dtype=np.float64) + _PI / 2.0)


def g_sanitize(d):
    out = dict(G_DEFAULTS)
    src = d or {}
    for k in G_FIELDS:
        if k not in src:
            continue
        v = src[k]
        dv = G_DEFAULTS[k]
        try:
            if isinstance(dv, int):
                out[k] = int(round(float(v)))
            elif isinstance(dv, float):
                out[k] = float(v)
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    if out["warp_mode"] not in WARP_MODES:
        out["warp_mode"] = G_DEFAULTS["warp_mode"]
    if out["sort_direction"] not in SORT_DIRECTIONS:
        out["sort_direction"] = G_DEFAULTS["sort_direction"]
    for k in ("warp_amount", "jpeg_amount", "block_amount", "sort_amount", "sort_threshold", "wave_amount",
              "slice_amount", "band_amount", "ascii_amount"):
        out[k] = float(min(max(out[k], 0.0), 1.0))
    out["warp_scale"] = float(min(max(out["warp_scale"], 4.0), 1024.0))
    out["jpeg_quality"] = float(min(max(out["jpeg_quality"], 1.0), 100.0))
    out["wave_period"] = float(min(max(out["wave_period"], 2.0), 1024.0))
    out["block_size"] = int(min(max(out["block_size"], 2), 256))
    out["slice_height"] = int(min(max(out["slice_height"], 1), 256))
    out["ascii_cell"] = int(min(max(out["ascii_cell"], 4), 64))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


def _h01(x, y, seed):
    """hash -> [0,1) over 16 bits (the same mapping everywhere in E4)."""
    return (_hash_u32(np.asarray(x), np.asarray(y), seed) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0


def _dct8(blocks):
    """(n,8,8) -> (n,8,8) DCT-II, F = C X C^T with the eight terms summed in order."""
    C = np.asarray(DCT_C, dtype=np.float64)
    T = np.zeros_like(blocks)
    for i in range(8):
        T = T + C[:, i][None, :, None] * blocks[:, i, :][:, None, :]
    F = np.zeros_like(blocks)
    for j in range(8):
        F = F + T[:, :, j][:, :, None] * C[:, j][None, None, :]
    return F


def _idct8(F):
    """(n,8,8) -> (n,8,8): X = C^T F C, eight terms in order."""
    C = np.asarray(DCT_C, dtype=np.float64)
    T = np.zeros_like(F)
    for u in range(8):
        T = T + C[u, :][None, :, None] * F[:, u, :][:, None, :]
    X = np.zeros_like(F)
    for v in range(8):
        X = X + T[:, :, v][:, :, None] * C[v, :][None, None, :]
    return X


def _jpeg_luma(Y, quality, amount, seed, f):
    """Y (H,W) 0..1 -> Y' through 8x8 DCT quantisation at `quality`; a share `amount` of the blocks gets
    a corrupted coefficient (the broken-macroblock look)."""
    H, W = Y.shape
    hb, wb = (H + 7) // 8, (W + 7) // 8
    Yp = np.pad(Y, ((0, hb * 8 - H), (0, wb * 8 - W)), mode="edge")
    blocks = Yp.reshape(hb, 8, wb, 8).transpose(0, 2, 1, 3).reshape(hb * wb, 8, 8) * 255.0 - 128.0
    q = float(quality)
    scale = 5000.0 / q if q < 50.0 else 200.0 - 2.0 * q
    Q = np.floor((np.asarray(JPEG_Q, dtype=np.float64) * scale + 50.0) / 100.0)
    Q = np.clip(Q, 1.0, 255.0)
    F = _dct8(blocks)
    K = np.floor(F / Q[None] + 0.5)
    if amount > 0.0:
        bi = np.arange(hb * wb)
        pick = _h01(bi, np.full(hb * wb, f + 3), seed) < amount
        pos = (_hash_u32(bi, np.full(hb * wb, f + 5), seed + 1) % np.uint32(64)).astype(np.int64)
        val = np.floor(_h01(bi, np.full(hb * wb, f + 9), seed + 2) * 63.0) - 31.0
        kf = K.reshape(hb * wb, 64)
        rows = bi[pick]
        kf[rows, pos[pick]] = kf[rows, pos[pick]] + val[pick]
        K = kf.reshape(hb * wb, 8, 8)
    X = _idct8(K * Q[None])
    out = (X + 128.0) / 255.0
    out = out.reshape(hb, wb, 8, 8).transpose(0, 2, 1, 3).reshape(hb * 8, wb * 8)[:H, :W]
    return np.clip(out, 0.0, 1.0)


def _sort_lines(x, thr, horizontal, seed, f, amount):
    """Pixel sort: on the chosen lines (a share `amount`, by hash), runs of pixels whose luma >= thr are
    sorted by luma, dark to light along the line."""
    H, W = x.shape[0], x.shape[1]
    out = x.copy()
    n_lines = H if horizontal else W
    pick = _h01(np.arange(n_lines), np.full(n_lines, f + 11), seed + 3) < amount
    L = luma(x)
    for li in range(n_lines):
        if not pick[li]:
            continue
        line = x[li] if horizontal else x[:, li]
        key = L[li] if horizontal else L[:, li]
        m = key >= thr
        if not m.any():
            continue
        # runs of True
        d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0]
        new = line.copy()
        for s0, e0 in zip(starts, ends):
            if e0 - s0 < 2:
                continue
            order = np.argsort(key[s0:e0], kind="stable")
            new[s0:e0] = line[s0:e0][order]
        if horizontal:
            out[li] = new
        else:
            out[:, li] = new
    return out


def glitch_render(rgb, st, frame=0):
    """One frame of FX Glitch: rgb (H,W,3) 0..1 -> float64 (H,W,3) 0..1."""
    st = dict(G_DEFAULTS, **(st or {}))
    x = np.asarray(rgb, dtype=np.float64)
    H, W = x.shape[0], x.shape[1]
    n = int(st["loop_frames"])
    f = int(frame) % n if n > 0 else int(frame)
    ph = (f / float(n)) if n > 0 else (f * 0.02)
    seed = int(st["pattern_seed"])
    yy = np.arange(H, dtype=np.float64)[:, None]
    xx = np.arange(W, dtype=np.float64)[None, :]

    # 1 warp
    wa = float(st["warp_amount"])
    if wa > 0.0:
        sc = max(float(st["warp_scale"]), 4.0)
        amp = wa * sc * 0.5
        mode = st["warp_mode"]
        if mode == "wave":
            dx = amp * _psin(_TWO_PI * (yy / sc + ph))
            X = xx + dx
            Y = np.broadcast_to(yy, (H, W))
        elif mode == "ripple":
            cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            r = amp * _psin(_TWO_PI * (d / sc - ph))
            dd = np.maximum(d, 1e-6)
            X = xx + (xx - cx) / dd * r
            Y = yy + (yy - cy) / dd * r
        else:   # twirl
            cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
            rr = max(math.sqrt(cx * cx + cy * cy), 1.0)
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rr
            ang = wa * 2.0 * np.clip(1.0 - d, 0.0, 1.0) * _psin(_TWO_PI * ph + _PI / 2.0)
            ca, sa = _pcos(ang), _psin(ang)
            X = cx + (xx - cx) * ca - (yy - cy) * sa
            Y = cy + (xx - cx) * sa + (yy - cy) * ca
        x = _bilinear(x, np.broadcast_to(Y, (H, W)), np.broadcast_to(X, (H, W)))

    # 2 jpeg
    ja = float(st["jpeg_amount"])
    if ja > 0.0:
        Y0 = luma(x)
        cr = x[..., 0] - Y0
        cb = x[..., 2] - Y0
        # chroma subsampled 2x2 (box), the cheap colour artifact
        def _sub2(a):   # 2x2 box, summed in the JS order ((a+b)+c)+d, nearest back up
            h2, w2 = H // 2, W // 2
            if h2 < 1 or w2 < 1:
                return a
            d = (a[0:2 * h2:2, 0:2 * w2:2] + a[0:2 * h2:2, 1:2 * w2:2] + a[1:2 * h2:2, 0:2 * w2:2] + a[1:2 * h2:2, 1:2 * w2:2]) * 0.25
            return nearest_up(d[..., None], 2, H, W)[..., 0]
        cr = _sub2(cr)
        cb = _sub2(cb)
        Y1 = _jpeg_luma(Y0, st["jpeg_quality"], ja, seed, f)
        R = Y1 + cr
        B = Y1 + cb
        G = (Y1 - 0.2126 * R - 0.0722 * B) / 0.7152
        x = np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)

    # 3 block glitch: a share of the blocks takes the content of a block nearby (the broken macroblock)
    ba = float(st["block_amount"])
    if ba > 0.0:
        bs = max(int(st["block_size"]), 2)
        hb, wb = (H + bs - 1) // bs, (W + bs - 1) // bs
        by = np.arange(hb)[:, None]
        bx = np.arange(wb)[None, :]
        pick = _h01(np.broadcast_to(bx, (hb, wb)), np.broadcast_to(by, (hb, wb)), seed + 21 + f) < ba
        ox = np.floor(_h01(np.broadcast_to(bx, (hb, wb)), np.broadcast_to(by, (hb, wb)), seed + 22 + f) * 9.0).astype(np.int64) - 4
        oy = np.floor(_h01(np.broadcast_to(bx, (hb, wb)), np.broadcast_to(by, (hb, wb)), seed + 23 + f) * 5.0).astype(np.int64) - 2
        sx = np.clip(bx + ox, 0, wb - 1)
        sy = np.clip(by + oy, 0, hb - 1)
        out = x.copy()
        for iy in range(hb):
            for ix in range(wb):
                if not pick[iy, ix]:
                    continue
                y0, x0 = iy * bs, ix * bs
                y1, x1 = min(y0 + bs, H), min(x0 + bs, W)
                sy0, sx0 = int(sy[iy, ix]) * bs, int(sx[iy, ix]) * bs
                h_, w_ = y1 - y0, x1 - x0
                src = x[sy0:sy0 + h_, sx0:sx0 + w_]
                out[y0:y0 + src.shape[0], x0:x0 + src.shape[1]] = src
        x = out

    # 4 pixel sort
    sa = float(st["sort_amount"])
    if sa > 0.0:
        x = _sort_lines(x, float(st["sort_threshold"]), st["sort_direction"] == "horizontal", seed, f, sa)

    # 5 wave: rows shifted by a sine, one period per loop
    wv = float(st["wave_amount"])
    if wv > 0.0:
        per = max(float(st["wave_period"]), 2.0)
        shift = np.floor(wv * W * 0.1 * _psin(_TWO_PI * (yy[:, 0] / per + ph)) + 0.5).astype(np.int64)
        out = np.empty_like(x)
        for yv in range(H):
            out[yv] = np.roll(x[yv], int(shift[yv]), axis=0)
        x = out

    # 6 slices: bands of slice_height, a share torn sideways
    sl = float(st["slice_amount"])
    if sl > 0.0:
        sh = max(int(st["slice_height"]), 1)
        nb = (H + sh - 1) // sh
        bi = np.arange(nb)
        pick = _h01(bi, np.full(nb, f + 31), seed + 4) < sl
        off = np.floor((_h01(bi, np.full(nb, f + 32), seed + 5) * 2.0 - 1.0) * sl * W * 0.25 + 0.5).astype(np.int64)
        out = x.copy()
        for b in range(nb):
            if pick[b] and off[b] != 0:
                y0, y1 = b * sh, min((b + 1) * sh, H)
                out[y0:y1] = np.roll(x[y0:y1], int(off[b]), axis=1)
        x = out

    # 7 bands: bands of 16 rows inverted
    bd = float(st["band_amount"])
    if bd > 0.0:
        nb = (H + 15) // 16
        bi = np.arange(nb)
        pick = _h01(bi, np.full(nb, f + 41), seed + 6) < bd
        rowpick = np.repeat(pick, 16)[:H]
        x = np.where(rowpick[:, None, None], 1.0 - x, x)

    # 8 ascii mosaic: cells to ramp glyphs in the cell's colour on black, blended by amount
    aa = float(st["ascii_amount"])
    if aa > 0.0:
        cell = max(int(st["ascii_cell"]), 4)
        hc, wc = (H + cell - 1) // cell, (W + cell - 1) // cell
        xp = np.pad(x, ((0, hc * cell - H), (0, wc * cell - W), (0, 0)), mode="edge")
        cells = xp.reshape(hc, cell, wc, cell, 3)
        mean = np.zeros((hc, wc, 3))                                           # summed in the JS order (dy, then dx)
        for dy in range(cell):
            for dx in range(cell):
                mean = mean + cells[:, dy, :, dx, :]
        mean = mean * (1.0 / (cell * cell))
        L = luma(mean)
        gi = np.clip(np.floor(L * 9.999), 0, 9).astype(np.int64)             # (hc,wc)
        glyphs = np.asarray([[[int(ch) for ch in row] for row in g] for g in ASCII_RAMP], dtype=np.float64)  # (10,7,5)
        # glyph pixel for every output pixel: cell-local coords scaled onto the 5x7 bitmap with 1 px margin
        ly = np.arange(cell)
        lx = np.arange(cell)
        inner = max(cell - 2, 1)
        gy = np.clip(np.floor((ly - 1) * 7.0 / inner), 0, 6).astype(np.int64)
        gx = np.clip(np.floor((lx - 1) * 5.0 / inner), 0, 4).astype(np.int64)
        edge_y = (ly == 0) | (ly == cell - 1)
        edge_x = (lx == 0) | (lx == cell - 1)
        bit = glyphs[gi][:, :, gy, :][:, :, :, gx]                           # (hc,wc,cell,cell)
        bit = bit * (~edge_y)[None, None, :, None] * (~edge_x)[None, None, None, :]
        colour = mean[:, :, None, None, :] * bit[..., None]
        asc = colour.transpose(0, 2, 1, 3, 4).reshape(hc * cell, wc * cell, 3)[:H, :W]
        x = x + (asc - x) * aa
    return np.clip(x, 0.0, 1.0)


G_PRESETS = {
    "corrupted jpeg": dict(G_DEFAULTS, jpeg_amount=0.08, jpeg_quality=8.0),
    "pixel sort (bright)": dict(G_DEFAULTS, sort_amount=1.0, sort_threshold=0.55),
    "datamosh blocks (loop 12)": dict(G_DEFAULTS, block_amount=0.12, block_size=24, jpeg_amount=0.02, jpeg_quality=15.0,
                                      loop_frames=12),
    "vhs tear (loop 24)": dict(G_DEFAULTS, slice_amount=0.25, slice_height=8, wave_amount=0.15, wave_period=160.0,
                               loop_frames=24),
    "wave melt (loop 36)": dict(G_DEFAULTS, warp_amount=0.6, warp_mode="wave", warp_scale=96.0, loop_frames=36),
    "twirl (loop 48)": dict(G_DEFAULTS, warp_amount=0.5, warp_mode="twirl", loop_frames=48),
    "ascii mosaic": dict(G_DEFAULTS, ascii_amount=1.0, ascii_cell=10),
    "glitch storm (loop 24)": dict(G_DEFAULTS, jpeg_amount=0.05, jpeg_quality=12.0, block_amount=0.06, block_size=16,
                                   sort_amount=0.15, sort_threshold=0.6, slice_amount=0.2, slice_height=6,
                                   band_amount=0.08, loop_frames=24),
}
G_PRESET_NAMES = [P_CUSTOM] + list(G_PRESETS.keys())


# ============================================================================= E5 (v1234): audio -> tracks
# FX Audio Tracks: features of a sound, one value per video frame, mapped onto FX fields as a PH_TRACK.
# Pure numpy (rfft per frame window). No JS mirror is needed: the pane plots the values the run ships.

A_FEATURES = ["envelope", "onset", "bass", "mids", "highs"]
A_DEFAULTS = {"fps": 24.0, "frames": 0, "smooth": 0.3, "gain": 1.0, "floor": 0.0}
A_BANDS = {"bass": (20.0, 150.0), "mids": (150.0, 2000.0), "highs": (2000.0, 20000.0)}


def audio_mono(waveform):
    """ComfyUI AUDIO waveform (B,C,T) / (C,T) / (T,) -> float64 mono (T,)."""
    w = np.asarray(waveform, dtype=np.float64)
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 2:
        w = w.mean(axis=0)
    return w


def audio_features(mono, sr, fps, n_frames=0):
    """-> (features dict name -> (n,) float64 in [0,1], n). One window per video frame (sr/fps samples,
    at least 256), rfft per window. envelope = RMS; onset = half-wave rectified spectral flux; bass /
    mids / highs = band energy share. Each raw curve is normalised by its 95th percentile."""
    sr = float(sr)
    fps = max(float(fps), 1.0)
    hop = max(int(round(sr / fps)), 1)
    total = int(len(mono))
    n = int(n_frames) if int(n_frames) > 0 else max(int(math.ceil(total / float(hop))), 1)
    win = max(hop, 256)
    env = np.zeros(n)
    flux = np.zeros(n)
    bands = {k: np.zeros(n) for k in A_BANDS}
    prev = None
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win) / win)
    for i in range(n):
        s0 = i * hop
        seg = mono[s0:s0 + win]
        if len(seg) < win:
            seg = np.concatenate([seg, np.zeros(win - len(seg))])
        env[i] = math.sqrt(float(np.mean(seg * seg)))
        spec = np.abs(np.fft.rfft(seg * hann))
        if prev is not None:
            flux[i] = float(np.sum(np.maximum(spec - prev, 0.0)))
        prev = spec
        tot = float(np.sum(spec)) + 1e-9
        for k, (lo, hi) in A_BANDS.items():
            m = (freqs >= lo) & (freqs < hi)
            bands[k][i] = float(np.sum(spec[m])) / tot
    out = {"envelope": env, "onset": flux}
    out.update(bands)
    for k in out:
        v = out[k]
        p = float(np.percentile(v, 95)) if n > 1 else float(v.max())
        out[k] = np.clip(v / p, 0.0, 1.0) if p > 1e-12 else np.zeros(n)
    return out, n


def smooth_curve(v, smooth):
    """Attack fast, release by `smooth` (0 = none, 1 = very slow): v' = max(v, prev * smooth)."""
    s = float(min(max(smooth, 0.0), 0.99))
    if s <= 0.0:
        return np.asarray(v, dtype=np.float64)
    out = np.zeros(len(v))
    prev = 0.0
    for i, x in enumerate(v):
        prev = max(float(x), prev * s)
        out[i] = prev
    return out


def audio_tracks(features, n, slots, smooth, gain, floor):
    """slots: [(param, feature, from, to)] -> PH_TRACK; the feature curve (smoothed, gained, floored
    to [floor, 1]) maps from -> to."""
    tr = {}
    g = float(gain)
    fl = float(min(max(floor, 0.0), 1.0))
    for param, feat, a, b in slots:
        if not param or param == "none" or param not in TRACK_PARAMS or feat not in features:
            continue
        v = smooth_curve(features[feat], smooth)
        v = np.clip(v * g, 0.0, 1.0)
        v = fl + (1.0 - fl) * v
        tr[param] = [float(a) + (float(b) - float(a)) * float(x) for x in v]
    return {"frames": int(n), "tracks": tr}


def make_test_beat(sr=22050, seconds=8.0, bpm=120.0, seed=1234):
    """A synthetic beat for the example (kick on the beat, hat on the off-beat, a bass line) -> float64 (T,)."""
    t = np.arange(int(sr * seconds)) / float(sr)
    out = np.zeros_like(t)
    beat = 60.0 / bpm
    nb = int(seconds / beat)
    for k in range(nb):
        t0 = k * beat
        m = (t >= t0) & (t < t0 + 0.25)
        tt = t[m] - t0
        out[m] += np.sin(2.0 * np.pi * (60.0 + 80.0 * np.exp(-tt * 30.0)) * tt) * np.exp(-tt * 12.0)            # kick
        m2 = (t >= t0 + beat * 0.5) & (t < t0 + beat * 0.5 + 0.08)
        rng = np.random.default_rng(seed + k)
        out[m2] += rng.standard_normal(int(m2.sum())) * np.exp(-(t[m2] - t0 - beat * 0.5) * 60.0) * 0.3      # hat
        note = [55.0, 55.0, 65.4, 49.0][k % 4]
        m3 = (t >= t0) & (t < t0 + beat)
        out[m3] += 0.25 * np.sign(np.sin(2.0 * np.pi * note * (t[m3] - t0))) * np.exp(-(t[m3] - t0) * 2.0)   # bass
    return np.clip(out / (np.max(np.abs(out)) + 1e-9) * 0.9, -1.0, 1.0)


# ============================================================================= v1235: screen and film
# FX Screen (SF / TV / display looks) and FX Film (film damage, the horror side). Fixed chains, every
# stage off at 0, loop by construction. Mirrored op for op in web/js/ph_fx_core.js.

S_DEFAULTS = {
    "posterize": 0, "solarize": 0.0,
    "false_colour": "none", "false_amount": 0.0,
    "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF",
    "interlace": 0.0, "interlace_dim": 0.3,
    "vroll": 0.0, "vroll_bar": 24,
    "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0,
    "mirror": "none", "barrel": 0.0,
    "loop_frames": 0, "pattern_seed": 0,
}
S_FIELDS = list(S_DEFAULTS.keys())
FALSE_COLOURS = ["none", "night green", "thermal iron", "hologram cyan", "amber tube", "x-ray"]
MIRRORS = ["none", "left", "right", "top", "bottom", "kaleido"]
S_NUMERIC = ["posterize", "solarize", "false_amount", "edge_glow", "edge_radius", "interlace", "interlace_dim",
             "vroll", "vroll_bar", "ghost", "ghost_offset", "ghost_angle", "barrel"]
S_INT = {"posterize", "vroll_bar"}

# false-colour ramps: luma 0 -> 1 along the stops (sRGB 0..255)
FALSE_RAMPS = {
    "night green": ((0, 8, 0), (0, 70, 10), (60, 200, 60), (210, 255, 200)),
    "thermal iron": ((0, 0, 0), (40, 0, 90), (160, 0, 120), (240, 90, 0), (255, 200, 0), (255, 255, 255)),
    "hologram cyan": ((0, 10, 20), (0, 90, 130), (60, 220, 255), (220, 255, 255)),
    "amber tube": ((10, 4, 0), (120, 50, 0), (255, 170, 0), (255, 240, 180)),
    "x-ray": ((255, 255, 255), (120, 160, 200), (20, 40, 80), (0, 0, 0)),
}

F_DEFAULTS = {
    "fade": 0.0, "flicker": 0.0, "weave": 0.0,
    "dust": 0.0, "dust_size": 2, "scratches": 0.0,
    "leak": 0.0, "burn": 0.0,
    "loop_frames": 0, "pattern_seed": 0,
}
F_FIELDS = list(F_DEFAULTS.keys())
F_NUMERIC = ["fade", "flicker", "weave", "dust", "dust_size", "scratches", "leak", "burn"]
WEAVE_ALONG = 8.0 / 1080.0    # v1653: at weave 1 the frame jumps by up to this share of its height (8 px at 1080 rows) ...
WEAVE_ACROSS = 4.0 / 1080.0   # ... and by half that share of its width
F_INT = {"dust_size"}
SCRATCH_LIGHT = 0.2      # v1585: share of light (base-side) scratches; a node widget outside F_FIELDS (appended)


def _hs(x, y, seed):
    """scalar hash -> [0,1) over 16 bits; mirrors hs() in ph_fx_core.js."""
    return float((_hash_u32(np.uint32(x), np.uint32(y), seed) & np.uint32(0xFFFF))) / 65536.0


INTERMITTENCY = 0.0      # v1590: how unevenly the reel is soiled (0 = evenly); node widget outside F_FIELDS


def _vnoise(t, step, salt, seed):
    """v1590: smooth 1D value noise over the frame number (random knots every `step` frames, smoothstep)."""
    k = t // step
    u = (t - k * step) / float(step)
    sm = u * u * (3.0 - 2.0 * u)
    a0 = _hs(k, salt, seed + 31)
    a1 = _hs(k + 1, salt, seed + 31)
    return a0 + (a1 - a0) * sm


def reel_level(f, iv, seed, kind):
    """v1590: how soiled the reel is at frame f -> a multiplier 0..1 for the amount of dirt. A slow random curve
    (two octaves, knots every 41 and 13 frames, no rhythm), iv = how uneven: 0 = 1.0 everywhere, 1 = clean stretches
    between dirty ones. Nothing fades in place: it only sets how many specks the next frames carry. Mirrored by
    reelLevel in JS."""
    if iv <= 0.0:
        return 1.0
    lv = 0.65 * _vnoise(f, 41, 600 + kind, seed) + 0.35 * _vnoise(f, 13, 620 + kind, seed)
    return 1.0 - iv + iv * min(max((lv - 0.35) / 0.3, 0.0), 1.0)


GATE_HAIR = 0.0          # v1590: hairs caught in the projector gate (node widget outside F_FIELDS, appended)
# v1689: the hair as the shadow it is. It hangs at the aperture, a little before the film, so the lens sees it out of
# focus: its shadow is the hair (HAIR_WIDTH) spread by a disc of the diameter distance / f-number (HAIR_BLUR). Both by
# the frame's short side: a hair of 0.05..0.09 mm on a frame 16 mm high. A strip through the middle of a disc covers
# 4 w / (pi b) of it (HAIR_STRIP), never more than HAIR_DEEPEST (stray light in the lens).
# v1690: nearer to the film. v1689 took the hair 0.25..0.4 mm before the film -- a grey band, and Frank's run of noir r41
# read as "too blurred". A hair in the gate is known as a dark, clear, squiggly line: it lies against the aperture
# plate, about 0.1 mm off the film ("to be that sharp the hair would be very close to the film"). At f/2..2.8 the
# disc is then 0.04..0.07 mm, NARROWER than the hair: there is a dark core, and only the edge is soft.
HAIR_WIDTH = (0.0034, 0.0016)      # thickness: smallest, and how much more (x the short side)
HAIR_BLUR = (0.0020, 0.0018)       # the disc where the hair is anchored: smallest, and how much more (x the short side)
HAIR_LEAN = (0.6, 0.8)             # the free end stands off the film a little: the disc at the tip is 1 + (this .. the sum) as wide
HAIR_STRIP = 1.2732                # 4 / pi
HAIR_DEEPEST = 0.92
HAIR_ROOT = (0.10, 0.35)           # near the edge it is caught in lint: over this share of its length up to so much thicker
HAIR_TIP = (0.88, 0.6)             # the tip runs out: from this share of its length on, down by so much
HAIR_JERK = (0.006, 0.004)         # it moves in jerks, pulled by the film and the lamp's draught: bend, tip (x the short side)
HAIR_REST = (3, 6)                 # frames it rests between two jerks: at least, and up to so many more
HAIR_FLUTTER = 0.0003              # what is left of a tremble in every frame (x the short side)
# v1713: a hair is no bracket: longer, and with a second bend against the first (a sideways swing of up to so much of its
# length, forth and back between root and tip).
HAIR_LONG = (0.08, 0.16)           # its length: smallest, and how much more (x the short side; before 0.06, 0.12)
HAIR_CURL = (0.05, 0.09)           # the second bend: smallest, and how much more (x its length)
# v1713: a diffuse line, its disc so many times as wide (thrown on a wall and filmed there it is as soft as the rest of
# that picture). v1717: in EVERY film -- the dark clear line of v1690 was still too strong in black and white (Frank,
# 25.12.: "colour is right, make black and white work like it"). On a wall the room's light fills the shadow; without a
# wall it is laid at HAIR_PALE of its density, which comes to the same look.
# HAIR_WALL_ROOT: on a wall it grows out of the window's dark rim: it is anchored this share of the way from the
# lit edge out to where the rim has gone dark (at 0.6 a tenth of the light is left there).
HAIR_SOFT = 3.0
HAIR_PALE = 0.5
HAIR_WALL_ROOT = 0.6


# v1691: a film varied by the run's seed. Everything that varies WALKS: a number that is 0 in the mean, 1 in spread,
# never beyond VARY_MOST, and moves a little from one seed to the next -- two seeds side by side give nearly the same
# film, VARY_SPAN seeds on most of it has changed, twice that and nothing of the first is left. No state: any seed gives its own value, in any order.
# Mirrored by varyAt / varyWalk / varyFactors in ph_fx_core.js, value for value (guard test_v1691).
VARY_SPAN = 8                      # seeds from one post to the next
VARY_MOST = 2.45                   # sqrt(3) * sqrt(2): the furthest the walk can go
VARY_SPREAD = {"flicker": 0.35, "weave": 0.3, "dust": 0.35, "scratches": 0.35, "gate_hair": 0.35}   # FX Film's own numbers: log spread at amount 1
VARY_HAIR = (0.07, 0.12, 0.12, 0.12)   # a hair in the gate: its place along the edge, bend, tilt, length (log)
_VARY_SALT = {"flicker": 11, "weave": 12, "dust": 13, "scratches": 14, "gate_hair": 15}


def vary_at(vs, base, salt, own=True):
    """where the seed vs stands between two posts -> (post, share 0..1 of the way to the next). own: each salt has its
    posts at other seeds, so not everything turns at once."""
    p = int(vs) + (int(_hs(salt, 5, base + 61) * VARY_SPAN) if own else 0)
    return p // VARY_SPAN, (p % VARY_SPAN) / float(VARY_SPAN)


def _post(k, salt, base):
    return _hs((k & 0x7FFFFFFF), 100 + salt, base + 67 + (k >> 31))


def vary_walk(vs, base, salt):
    """the walk of one thing (salt) at the seed vs."""
    k, u = vary_at(vs, base, salt)
    s = u * u * (3.0 - 2.0 * u)
    return (math.sqrt(1.0 - s) * (2.0 * _post(k, salt, base) - 1.0) + math.sqrt(s) * (2.0 * _post(k + 1, salt, base) - 1.0)) * math.sqrt(3.0)


def vary_factors(vs, base, amount):
    """what FX Film's own numbers are multiplied by at this seed."""
    return {k: math.exp(float(amount) * s * vary_walk(vs, base, _VARY_SALT[k])) for k, s in VARY_SPREAD.items()}


def gate_hair_mask(H, W, gh, f, seed, vary=None, soft=1.0):
    """v1590: hairs in the gate -> a mask (H, W). A hair sits in the projector, not on the film: it keeps its
    place over seconds (48..191 frames, then a gap), does not weave with the picture, reaches in from an edge and is
    gone from one frame to the next. Mirrored by gateHairMask in JS.
    v1689: the mask is the DENSITY of its shadow (0 = light, never 1), wider and paler where the hair stands off the
    film, moving in jerks instead of trembling. v1690: a dark line with a soft edge (it lies close to the film), not a
    grey band. See HAIR_* above.
    v1713: ONE hair at a time, whatever gh is -- gh is how readily one is caught (measured over 60 seeds: 1 = a hair in 70
    of 100 frames, 0.5 = in 36). Before, above 0.5 there were two, and a value of 0.5 varied by
    the seed to 0.55 gave two as well. soft: how many times as wide the disc is (a film thrown on a wall).
    v1691, vary (seed, amount): the hairs keep their times; every VARY_SPAN seeds each is another hair, in between it
    shifts a little along its edge, bends and stretches."""
    m = np.zeros((H, W))
    mn = float(min(H, W))
    for j in range(1 if gh > 0.0 else 0):
        L = 48 + int(math.floor(_hs(j, 701, seed + 41) * 144.0))
        ph = int(math.floor(_hs(j, 703, seed + 41) * L))
        e = (f + ph) // L
        t = (f + ph) - e * L
        key = j * 1009 + e
        life = int(math.floor(L * (0.45 + 0.5 * _hs(key, 1, seed + 43))))
        if t >= life or _hs(key, 2, seed + 43) < 1.0 - gh:
            continue
        w1 = w2 = w3 = w4 = 0.0
        sh = seed                                           # the seed this hair's looks come from
        if vary is not None:
            pk, _u = vary_at(vary[0], seed, 5000 + key)
            sh = seed + 1 + int(_post(pk, 5000 + key, seed) * 65536.0)
            w1, w2, w3, w4 = (float(vary[1]) * a * vary_walk(vary[0], seed, 6000 + 4 * key + i) for i, a in enumerate(VARY_HAIR))
        side = int(math.floor(_hs(key, 3, sh + 43) * 4.0))
        ln = (HAIR_LONG[0] + HAIR_LONG[1] * _hs(key, 4, sh + 43)) * mn
        al = 0.1 + 0.8 * _hs(key, 5, sh + 43)
        if vary is not None:
            ln = ln * math.exp(w4)
            al = min(max(al + w1, 0.04), 0.96)
        if side == 0:
            ax, ay, dx, dy = al * W, -2.0, 0.0, 1.0
        elif side == 1:
            ax, ay, dx, dy = al * W, H + 1.0, 0.0, -1.0
        elif side == 2:
            ax, ay, dx, dy = -2.0, al * H, 1.0, 0.0
        else:
            ax, ay, dx, dy = W + 1.0, al * H, -1.0, 0.0
        tx, ty = -dy, dx
        rest = HAIR_REST[0] + int(math.floor(_hs(key, 12, seed + 43) * HAIR_REST[1]))
        s = key * 131 + t // rest                           # the jerk it rests in
        bend = (_hs(key, 6, sh + 43) * 2.0 - 1.0) * 0.9 + w2 + ((_hs(s, 9001 + j, seed + 45) * 2.0 - 1.0) * HAIR_JERK[0] + (_hs(f, 9201 + j, seed + 45) * 2.0 - 1.0) * HAIR_FLUTTER) * mn / ln
        tilt = (_hs(key, 7, sh + 43) * 2.0 - 1.0) * 0.6 + w3 + ((_hs(s, 9101 + j, seed + 45) * 2.0 - 1.0) * HAIR_JERK[1] + (_hs(f, 9301 + j, seed + 45) * 2.0 - 1.0) * HAIR_FLUTTER) * mn / ln
        reach = ln * (0.6 + 0.4 * _hs(key, 8, sh + 43))
        ex, ey = ax + dx * reach + tx * ln * tilt, ay + dy * reach + ty * ln * tilt
        cx, cy = ax + dx * ln * 0.5 + tx * ln * bend, ay + dy * ln * 0.5 + ty * ln * bend
        w0 = (HAIR_WIDTH[0] + HAIR_WIDTH[1] * _hs(key, 9, sh + 43)) * mn
        b0 = (HAIR_BLUR[0] + HAIR_BLUR[1] * _hs(key, 10, sh + 43)) * mn * soft
        lean = HAIR_LEAN[0] + HAIR_LEAN[1] * _hs(key, 11, sh + 43)
        curl = (HAIR_CURL[0] + HAIR_CURL[1] * _hs(key, 13, sh + 43)) * (1.0 if _hs(key, 14, sh + 43) < 0.5 else -1.0) * ln
        n = max(8, int(ln * 1.3))
        for q in range(n + 1):
            u = q / float(n)
            c = curl * 10.4 * u * (1.0 - u) * (1.0 - 2.0 * u)      # forth and back, 1 x curl at most (10.4 = 6 sqrt 3)
            px = (1.0 - u) * (1.0 - u) * ax + 2.0 * (1.0 - u) * u * cx + u * u * ex + tx * c
            py = (1.0 - u) * (1.0 - u) * ay + 2.0 * (1.0 - u) * u * cy + u * u * ey + ty * c
            w = w0
            if u < HAIR_ROOT[0]:
                w = w0 * (1.0 + HAIR_ROOT[1] * (1.0 - u / HAIR_ROOT[0]))
            elif u > HAIR_TIP[0]:
                w = w0 * (1.0 - HAIR_TIP[1] * (u - HAIR_TIP[0]) / (1.0 - HAIR_TIP[0]))
            b = b0 * (1.0 + lean * u) + 1.0                 # ... and a pixel is a pixel wide
            p = min(HAIR_DEEPEST, HAIR_STRIP * w / b)
            hw = 0.5 * (b + w)
            y0, y1 = max(int(math.floor(py - hw)), 0), min(int(math.floor(py + hw)) + 1, H - 1)
            x0, x1 = max(int(math.floor(px - hw)), 0), min(int(math.floor(px + hw)) + 1, W - 1)
            if y0 > y1 or x0 > x1:
                continue
            gy = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] - py
            gx = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] - px
            d = np.sqrt(gx * gx + gy * gy) / hw             # a strip spread by a disc: flat in the middle, and the edge
            q = np.maximum(1.0 - d * d, 0.0)                # rises as the power 1.5 (the chord of the disc, summed over the strip)
            cov = p * q * np.sqrt(q)
            np.maximum(m[y0:y1 + 1, x0:x1 + 1], cov, out=m[y0:y1 + 1, x0:x1 + 1])
    return m


def gate_hair_lay(x, gh, f, seed, vary=None):
    """v1689: the hair's shadow on a frame (H, W, 3) -- it takes light away and adds none, so picture and grain show
    through where it is pale. Laid LAST: the hair is in the projector, it shades everything that is on the film.
    (A film thrown on a wall: gate_hair_wall -- the wall's own light is not the projector's.)"""
    if gh <= 0.0:
        return x
    return x * (1.0 - HAIR_PALE * gate_hair_mask(x.shape[0], x.shape[1], gh, f, seed, vary, HAIR_SOFT)[..., None])   # v1717: soft and pale


def gate_hair_wall(H, W, gh, f, seed, vary, lit, rim):
    """v1713: the hair of a film thrown on a wall -> its density (H, W) on the wall's picture, None = no hair. lit, rim:
    the projected window's boxes (its lit edge, and out to where that edge has gone dark). ph_film_recipe.window() lays
    it: only the projected light goes, the room's light and the glow around the picture stay."""
    if gh <= 0.0:
        return None
    m = gate_hair_mask(H, W, gh, f, seed, vary, HAIR_SOFT)
    if not m.any():
        return None
    try:
        from . import ph_film_gate as _GT
    except ImportError:
        import ph_film_gate as _GT
    return _GT.into(m, tuple(a + HAIR_WALL_ROOT * (b - a) for a, b in zip(lit, rim)))

TRACK_PARAMS = TRACK_PARAMS + S_NUMERIC + F_NUMERIC
INT_PARAMS = INT_PARAMS | S_INT | F_INT


def _san(d, defaults, fields):
    out = dict(defaults)
    src = d or {}
    for k in fields:
        if k not in src:
            continue
        v = src[k]
        dv = defaults[k]
        try:
            if isinstance(dv, int):
                out[k] = int(round(float(v)))
            elif isinstance(dv, float):
                out[k] = float(v)
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    return out


def s_sanitize(d):
    out = _san(d, S_DEFAULTS, S_FIELDS)
    if out["false_colour"] not in FALSE_COLOURS:
        out["false_colour"] = "none"
    if out["mirror"] not in MIRRORS:
        out["mirror"] = "none"
    for k in ("solarize", "false_amount", "edge_glow", "interlace_dim", "vroll", "ghost"):
        out[k] = float(min(max(out[k], 0.0), 1.0))
    out["posterize"] = int(min(max(out["posterize"], 0), 64))
    if out["posterize"] == 1:
        out["posterize"] = 2
    out["edge_radius"] = float(min(max(out["edge_radius"], 0.0), 64.0))
    out["interlace"] = float(min(max(out["interlace"], 0.0), 64.0))
    out["vroll_bar"] = int(min(max(out["vroll_bar"], 0), 1024))
    out["ghost_offset"] = float(min(max(out["ghost_offset"], 0.0), 512.0))
    out["barrel"] = float(min(max(out["barrel"], -1.0), 1.0))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


def f_sanitize(d):
    out = _san(d, F_DEFAULTS, F_FIELDS)
    for k in ("fade", "flicker", "weave", "dust", "scratches", "leak", "burn"):
        out[k] = float(min(max(out[k], 0.0), 1.0))
    out["dust_size"] = int(min(max(out["dust_size"], 1), 16))
    out["loop_frames"] = int(min(max(out["loop_frames"], 0), 4096))
    return out


def ramp_colour(L, stops):
    """luma (h,w) in 0..1 -> rgb (h,w,3) 0..1 along the stops, linear between them."""
    st = np.asarray(stops, dtype=np.float64) / 255.0
    n = len(st)
    pos = np.clip(L, 0.0, 1.0) * (n - 1)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 2)
    t = (pos - i0)[..., None]
    return st[i0] + (st[i0 + 1] - st[i0]) * t


def _sobel(L):
    """Edge magnitude of (h,w) luma, replicated edges, Sobel 3x3, divided by 8 (-> about 0..1)."""
    p = np.pad(L, 1, mode="edge")
    gx = ((p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2]))
    gy = ((p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]))
    return np.sqrt(gx * gx + gy * gy) / 8.0


def screen_render(rgb, st, frame=0):
    st = dict(S_DEFAULTS, **(st or {}))
    x = np.asarray(rgb, dtype=np.float64)
    H, W = x.shape[0], x.shape[1]
    n = int(st["loop_frames"])
    f = int(frame) % n if n > 0 else int(frame)
    ph = (f / float(n)) if n > 0 else (f * 0.02)
    seed = int(st["pattern_seed"])
    yy = np.arange(H, dtype=np.float64)[:, None]
    xx = np.arange(W, dtype=np.float64)[None, :]

    # 1 posterize
    pl = int(st["posterize"])
    if pl >= 2:
        d = pl - 1
        x = np.clip(np.floor(x * d + 0.5), 0, d) / float(d)
    # 2 solarize: values above 0.5 fold down, mixed by amount
    so = float(st["solarize"])
    if so > 0.0:
        x = x + (np.where(x > 0.5, 1.0 - x, x) * 2.0 - x) * so
    # 3 false colour
    fa = float(st["false_amount"])
    if fa > 0.0 and st["false_colour"] in FALSE_RAMPS:
        L = luma(x)
        x = x + (ramp_colour(L, FALSE_RAMPS[st["false_colour"]]) - x) * fa
    # 4 edge glow: Sobel edges, blurred, added in edge_colour
    eg = float(st["edge_glow"])
    if eg > 0.0:
        c = parse_hex(st["edge_colour"])
        c = (c[0] if len(c) else parse_hex(S_DEFAULTS["edge_colour"])[0]).astype(np.float64) / 255.0
        e = np.clip(_sobel(luma(x)) * 2.0, 0.0, 1.0)[..., None]
        e = blur(e, st["edge_radius"]) if float(st["edge_radius"]) > 0.0 else e
        x = np.clip(x + e * c[None, None, :] * eg, 0.0, 1.0)
    # 5 interlace: the odd field shifted sideways and dimmed (the broken broadcast)
    il = float(st["interlace"])
    if il > 0.0:
        sh = _rnd(il)
        odd = (np.arange(H) % 2) == 1
        out = x.copy()
        out[odd] = np.roll(x[odd], sh, axis=1) * (1.0 - float(st["interlace_dim"]))
        x = np.clip(out, 0.0, 1.0)
    # 6 vertical roll: the frame rolls once per loop, a dark blanking bar at the seam
    vr = float(st["vroll"])
    if vr > 0.0:
        off = int(math.floor(ph * H + 0.5)) % H
        rows = (np.arange(H) + off) % H
        out = x[rows]
        bar = int(st["vroll_bar"])
        if bar > 0:
            seam = (H - off) % H
            d = (np.arange(H) - seam) % H
            dim = np.where(d < bar, 1.0 - vr * (1.0 - d / float(bar)), 1.0)
            out = out * dim[:, None, None]
        x = np.clip(out, 0.0, 1.0)
    # 7 ghost: a translucent copy offset along ghost_angle, drifting once around per loop
    gh = float(st["ghost"])
    if gh > 0.0:
        ang = math.radians(float(st["ghost_angle"])) + _TWO_PI * ph
        dx = float(st["ghost_offset"]) * _pcos(np.array(ang))
        dy = float(st["ghost_offset"]) * _psin(np.array(ang))
        g = _bilinear(x, np.broadcast_to(yy - dy, (H, W)), np.broadcast_to(xx - dx, (H, W)))
        x = np.clip(x + g * gh, 0.0, 1.0) if gh < 1.0 else np.clip(np.maximum(x, g), 0.0, 1.0)
    # 8 mirror: one half folded onto the other (index map, fold at the middle)
    mm = st["mirror"]
    if mm != "none":
        xi = np.arange(W)
        yi = np.arange(H)
        if mm in ("left", "kaleido"):
            xi = np.where(xi * 2 < W, xi, W - 1 - xi)
        elif mm == "right":
            xi = np.where(xi * 2 >= W, xi, W - 1 - xi)
        if mm in ("top", "kaleido"):
            yi = np.where(yi * 2 < H, yi, H - 1 - yi)
        elif mm == "bottom":
            yi = np.where(yi * 2 >= H, yi, H - 1 - yi)
        x = x[yi][:, xi]
    # 9 barrel / pincushion: radial remap
    br = float(st["barrel"])
    if abs(br) > 1e-9:
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
        rr = max(math.sqrt(cx * cx + cy * cy), 1.0)
        u = (xx - cx) / rr
        v = (yy - cy) / rr
        r2 = u * u + v * v
        k = 1.0 + br * 0.5 * r2
        X = cx + u * k * rr
        Y = cy + v * k * rr
        x = _bilinear(x, np.broadcast_to(Y, (H, W)), np.broadcast_to(X, (H, W)))
    return np.clip(x, 0.0, 1.0)


def film_render(rgb, st, frame=0):
    st = dict(F_DEFAULTS, **(st or {}))
    x = np.asarray(rgb, dtype=np.float64)
    H, W = x.shape[0], x.shape[1]
    n = int(st["loop_frames"])
    f = int(frame) % n if n > 0 else int(frame)
    seed = int(st["pattern_seed"])
    iv = float(st.get("intermittency", INTERMITTENCY))
    yy = np.arange(H, dtype=np.float64)[:, None]
    xx = np.arange(W, dtype=np.float64)[None, :]
    # 1 fade: lifted blacks, less contrast, a warm cast
    fd = float(st["fade"])
    if fd > 0.0:
        L = luma(x)
        sep = np.stack([L * 0.95 + 0.08, L * 0.85 + 0.05, L * 0.65 + 0.02], axis=-1)
        x = x * (1.0 - fd * 0.35) + fd * 0.12
        x = x + (sep - x) * fd * 0.5
    # 2 flicker: whole-frame brightness, a hash per frame
    fl = float(st["flicker"])
    if fl > 0.0:
        v = float((_hash_u32(np.uint32(f + 3), np.uint32(17), seed) & np.uint32(0xFFFF))) / 65536.0
        x = x * (1.0 + (v - 0.5) * fl * 0.6)          # v1590: the projector flickers all the time
    # 3 gate weave: the frame jumps a few pixels, a hash per frame
    wv = float(st["weave"])                            # v1590: the gate weaves all the time
    jx = 0
    if wv > 0.0:
        # v1653: by the frame's size, and more along the film than across (measured on a print: 0.11 % of the height
        # against 0.05 % of the width). At 1080 rows it is the 8 px it always was; across it is half that share.
        jx = int(math.floor((float((_hash_u32(np.uint32(f + 5), np.uint32(19), seed) & np.uint32(0xFFFF))) / 65536.0 * 2.0 - 1.0) * wv * (W * WEAVE_ACROSS) + 0.5))
        jy = int(math.floor((float((_hash_u32(np.uint32(f + 7), np.uint32(23), seed) & np.uint32(0xFFFF))) / 65536.0 * 2.0 - 1.0) * wv * (H * WEAVE_ALONG) + 0.5))
        rows = np.clip(np.arange(H) - jy, 0, H - 1)
        cols = np.clip(np.arange(W) - jx, 0, W - 1)
        x = x[rows][:, cols]
    # 4 dust: specks on the film -- each sits on ONE frame (new places every frame); how many follows the reel
    du = float(st["dust"]) * reel_level(f, iv, seed, 2)
    if du > 0.0:
        k = int(math.floor(du * 60.0 + 0.5))
        s_ = max(int(st["dust_size"]), 1)
        out = x.copy()
        for i in range(k):
            px = int(math.floor(float((_hash_u32(np.uint32(i), np.uint32(f + 31), seed + 1) & np.uint32(0xFFFF))) / 65536.0 * W))
            py = int(math.floor(float((_hash_u32(np.uint32(i), np.uint32(f + 37), seed + 2) & np.uint32(0xFFFF))) / 65536.0 * H))
            sz = 1 + int(math.floor(float((_hash_u32(np.uint32(i), np.uint32(f + 41), seed + 3) & np.uint32(0xFFFF))) / 65536.0 * s_))
            light = (float((_hash_u32(np.uint32(i), np.uint32(f + 43), seed + 4) & np.uint32(0xFFFF))) / 65536.0) < 0.25
            val = 0.9 if light else 0.05
            out[py:min(py + sz, H), px:min(px + sz, W)] = val
        x = out
    # 5 scratches (v1590 tramlines): a scratch runs along the film. The film moves through the gate, so in every frame
    # it covers the WHOLE height; only in its first and its last frame it starts / ends part-way down. It lasts
    # 1..5 s, then a gap; its place drifts slowly and weaves with the picture; its strength varies along the FILM, so
    # its breaks change every frame. Mostly dark (emulsion side); the share of light ones (base side) is scratch_light.
    sc = float(st["scratches"])
    if sc > 0.0:
        k = int(math.floor(sc * 6.0 + 0.5))
        lf = float(st.get("scratch_light", SCRATCH_LIGHT))
        out = x.copy()
        for i in range(k):
            L = 24 + int(math.floor(_hs(i, 211, seed + 5) * 96.0))
            ph = int(math.floor(_hs(i, 223, seed + 5) * L))
            e = (f + ph) // L
            t = (f + ph) - e * L
            key = i * 977 + e
            if iv > 0.0 and _hs(key, 9, seed + 11) < iv * 0.7:
                continue                                  # this stretch of film has no scratch here
            life = max(1, int(math.floor(L * (0.55 + 0.45 * _hs(key, 10, seed + 11)))))
            if t >= life:
                continue
            base = _hs(key, 1, seed + 11) * W
            drift = (_hs(key, 2, seed + 11) * 2.0 - 1.0) * 0.35
            kk = t // 8
            u = (t - kk * 8) / 8.0
            sm = u * u * (3.0 - 2.0 * u)
            w0 = (_hs(key, 300 + kk, seed + 12) * 2.0 - 1.0) * 1.5
            w1 = (_hs(key, 301 + kk, seed + 12) * 2.0 - 1.0) * 1.5
            jj = (_hs(f, 8100 + key, seed + 15) * 2.0 - 1.0) * 2.5 if _hs(f, 8000 + key, seed + 15) < 0.12 else 0.0
            cx = base + drift * t + w0 + (w1 - w0) * sm + jx + jj          # v1591: now and then a 1..3 px jump
            cx = math.fmod(cx, W)
            if cx < 0.0:
                cx = cx + W
            width = 1.0 + _hs(key, 3, seed + 11) * 2.0
            val = 0.92 if _hs(key, 4, seed + 11) < lf else 0.04
            strength = (0.55 + _hs(key, 5, seed + 11) * 0.4) * (0.35 + 0.65 * _vnoise(f, 3, 7000 + key, seed))   # v1591: flicker
            y0, y1 = 0, H
            if t == 0:
                y0 = int(math.floor(_hs(key, 8, seed + 11) * H))          # the damage starts part-way down
            if t == life - 1:
                y1 = max(1, int(math.floor(_hs(key, 7, seed + 11) * H)))   # ... and ends part-way down
            if y1 <= y0:
                continue
            yv = np.arange(y0, y1)
            fy = yv + f * H                                   # the place on the FILM: the breaks move through
            ki = fy // 48
            uy = (fy - ki * 48) / 48.0
            sy = uy * uy * (3.0 - 2.0 * uy)
            a0 = _h01(np.full(yv.shape, key, np.int64), ki + 500, seed + 13)
            a1 = _h01(np.full(yv.shape, key, np.int64), ki + 501, seed + 13)
            gap = _h01(np.full(yv.shape, key, np.int64), fy // 10 + 900, seed + 14) < 0.42   # v1591: dashed, ~58 % visible
            o = np.where(gap, 0.0, 0.45 + 0.55 * (a0 + (a1 - a0) * sy))
            half = width / 2.0
            for xi in range(int(math.floor(cx - half - 0.5)), int(math.floor(cx + half + 0.5)) + 1):
                cov = min(max(half + 0.5 - abs(xi - cx), 0.0), 1.0)
                if cov <= 0.0:
                    continue
                col = xi % W
                a = (strength * cov) * o
                out[y0:y1, col, :] = out[y0:y1, col, :] * (1.0 - a)[:, None] + (val * a)[:, None]
        # v1591 flash streaks (measured on real footage): short vertical streaks anywhere across the width, 1..6 frames,
        # part of the height, dashed; how many follows the reel. Each slot has 8-frame windows with one run inside.
        kf = int(math.floor(sc * 10.0 + 0.5))
        dens = 0.5 * reel_level(f, iv, seed, 5)
        for i2 in range(kf):
            ph2 = int(math.floor(_hs(i2, 241, seed + 6) * 8.0))
            e2 = (f + ph2) // 8
            t2 = (f + ph2) - e2 * 8
            key2 = 50000 + i2 * 131 + e2
            if _hs(key2, 3, seed + 16) >= dens:
                continue
            rl = 1 + int(math.floor(_hs(key2, 1, seed + 16) * 6.0))
            so = int(math.floor(_hs(key2, 2, seed + 16) * (8 - rl + 1)))
            if t2 < so or t2 >= so + rl:
                continue
            cx2 = math.fmod(_hs(key2, 4, seed + 16) * W + jx, W)
            if cx2 < 0.0:
                cx2 = cx2 + W
            ln2 = (0.25 + 0.75 * _hs(key2, 6, seed + 16)) * H
            y0 = int(math.floor(_hs(key2, 5, seed + 16) * (H - ln2)))
            y1 = min(int(math.floor(y0 + ln2)), H)
            if y1 <= y0:
                continue
            half = (0.8 + 0.8 * _hs(key2, 7, seed + 16)) / 2.0
            val = 0.92 if _hs(key2, 8, seed + 16) < lf else 0.04
            strength = (0.35 + 0.45 * _hs(key2, 9, seed + 16)) * (0.5 + 0.5 * _hs(f, 9000 + i2, seed + 17))
            yv = np.arange(y0, y1)
            fy = yv + f * H
            o = np.where(_h01(np.full(yv.shape, key2, np.int64), fy // 10 + 900, seed + 14) < 0.42, 0.0, 1.0)
            for xi in range(int(math.floor(cx2 - half - 0.5)), int(math.floor(cx2 + half + 0.5)) + 1):
                cov = min(max(half + 0.5 - abs(xi - cx2), 0.0), 1.0)
                if cov <= 0.0:
                    continue
                col = xi % W
                a = (strength * cov) * o
                out[y0:y1, col, :] = out[y0:y1, col, :] * (1.0 - a)[:, None] + (val * a)[:, None]
        x = out
    # 6 light leak: a warm soft blob drifting (loop noise, large scale)
    lk = float(st["leak"])
    if lk > 0.0:
        nz = loop_noise(H, W, max(H, W) * 0.6, 3.0, f, n, seed + 9)
        blob = np.clip((nz - 0.45) * 2.5, 0.0, 1.0)[..., None]
        x = x + blob * np.array([1.0, 0.45, 0.1])[None, None, :] * lk * 0.8
    # 7 burn: the corners darken with a warm rim
    bn = float(st["burn"])
    if bn > 0.0:
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
        rr = max(math.sqrt(cx * cx + cy * cy), 1.0)
        d = np.sqrt((xx - cx) * (xx - cx) + (yy - cy) * (yy - cy)) / rr
        edge = np.clip((d - 0.55) / 0.45, 0.0, 1.0)[..., None]
        rim = np.clip(1.0 - np.abs(d - 0.75) / 0.12, 0.0, 1.0)[..., None]
        x = x * (1.0 - bn * edge) + rim * np.array([0.9, 0.35, 0.05])[None, None, :] * bn * 0.6
    # 8 hair in the gate (v1590): in the projector, not on the film -- after the weave, it stays put (v1689: FX Film lays it
    #   after the marks of a bank or a recipe too: it passes gate_hair 0 here and calls gate_hair_lay itself)
    gh = float(st.get("gate_hair", GATE_HAIR))
    if gh > 0.0:
        x = gate_hair_lay(x, gh, f, seed)                  # v1689: a shadow (see HAIR_*), not a painted line
    return np.clip(x, 0.0, 1.0)


S_PRESETS = {
    "hologram (loop 24)": dict(S_DEFAULTS, false_colour="hologram cyan", false_amount=0.9, interlace=2.0, interlace_dim=0.35,
                               ghost=0.35, ghost_offset=6.0, vroll=0.0, loop_frames=24),
    "night vision": dict(S_DEFAULTS, false_colour="night green", false_amount=1.0, edge_glow=0.2, edge_radius=4.0,
                         edge_colour="#80FF80", barrel=0.25),
    "thermal camera": dict(S_DEFAULTS, false_colour="thermal iron", false_amount=1.0, posterize=12),
    "tron edges": dict(S_DEFAULTS, posterize=4, false_colour="x-ray", false_amount=0.0, edge_glow=1.0, edge_radius=8.0,
                       edge_colour="#40E0FF", solarize=0.0),
    "broken broadcast (loop 36)": dict(S_DEFAULTS, interlace=6.0, interlace_dim=0.4, vroll=0.8, vroll_bar=40, loop_frames=36),
    "double exposure (loop 48)": dict(S_DEFAULTS, ghost=0.5, ghost_offset=24.0, loop_frames=48),
    "kaleidoscope": dict(S_DEFAULTS, mirror="kaleido", barrel=-0.3),
    "solarized poster": dict(S_DEFAULTS, posterize=6, solarize=1.0),
}
S_PRESET_NAMES = [P_CUSTOM] + list(S_PRESETS.keys())
F_PRESETS = {
    "aged film (loop 48)": dict(F_DEFAULTS, fade=0.6, flicker=0.3, weave=0.3, dust=0.4, dust_size=2, scratches=0.5, burn=0.3, loop_frames=48),
    "silent horror (loop 24)": dict(F_DEFAULTS, fade=0.9, flicker=0.6, weave=0.6, dust=0.7, dust_size=3, scratches=0.8, burn=0.5, loop_frames=24),
    "found footage (loop 36)": dict(F_DEFAULTS, fade=0.2, flicker=0.15, weave=0.15, dust=0.15, scratches=0.2, loop_frames=36),
    "light leaks (loop 36)": dict(F_DEFAULTS, leak=0.8, fade=0.2, loop_frames=36),
    "burnt reel": dict(F_DEFAULTS, burn=1.0, fade=0.4, dust=0.3),
}
F_PRESET_NAMES = [P_CUSTOM] + list(F_PRESETS.keys())


# ============================================================================= v1236: the sample clip
# A procedural test clip the panes show before a run (and ULSFXSampleClip renders): sky with a sun and
# stars, hills, a perspective ground grid rolling towards the viewer, a bouncing shaded ball with its
# shadow, a tower with blinking windows, a colour strip. Everything hangs on frame / n: frame n == frame 0.
# Mirrored op for op by sampleFrame in web/js/ph_fx_core.js (the pane and the node show the same clip).

SAMPLE_W, SAMPLE_H = 320, 240
SAMPLE_STRIP = ((0.9, 0.15, 0.15), (0.95, 0.55, 0.1), (0.95, 0.9, 0.2), (0.2, 0.8, 0.3),
                (0.2, 0.85, 0.9), (0.2, 0.35, 0.9), (0.85, 0.3, 0.8), (0.95, 0.95, 0.95))


def _pp(t):
    """ping-pong of t in [0, 2) -> [0, 1]: up then down."""
    return t if t < 1.0 else 2.0 - t


def sample_frame(frame, n, h=SAMPLE_H, w=SAMPLE_W):
    """One frame (h, w, 3) float64 0..1 of the sample clip; n frames make the loop (n <= 0: 24).
    v1587 (Frank: "a cool blue, a bit of raster, a bit of 3D like Elite"): the same test content as v1236 -- a sky
    gradient (banding), stars (fine detail), a soft glowing light, hills, a perspective grid rolling in (motion,
    thin lines), a bouncing shaded ball with its shadow, blinking windows, the eight-colour strip -- in a cool
    blue vector look: a ringed planet with latitude bands, cyan wireframe grid fading with depth, a chrome sphere
    with grid lines, HUD corner brackets, a framed colour strip, light scanlines."""
    n = int(n) if int(n) > 0 else 24
    f = int(frame) % n
    u = f / float(n)
    h, w = int(h), int(w)
    a = w / float(h)
    X = (np.arange(w, dtype=np.float64) / float(max(w - 1, 1)))[None, :]
    Y = (np.arange(h, dtype=np.float64) / float(max(h - 1, 1)))[:, None]
    X = np.broadcast_to(X, (h, w))
    Y = np.broadcast_to(Y, (h, w))
    xi = np.broadcast_to(np.arange(w)[None, :], (h, w))
    yi = np.broadcast_to(np.arange(h)[:, None], (h, w))
    HZ = 0.62
    # sky: deep space blue to a cold teal at the horizon
    t = np.clip(Y / HZ, 0.0, 1.0)
    t = t * t
    R = 0.01 + (0.04 - 0.01) * t
    G = 0.02 + (0.16 - 0.02) * t
    B = 0.07 + (0.34 - 0.07) * t
    # the planet: halo, a shaded disc with latitude bands, a tilted ring (front half over the disc)
    rp = 0.16
    px = (X - 0.72) * a / rp
    py = (Y - 0.36) / rp
    pd = px * px + py * py
    glow = np.maximum(0.0, 1.0 - pd / 4.0) * 0.18
    R = R + glow * 0.3
    G = G + glow * 0.7
    B = B + glow * 1.0
    disc = pd < 1.0
    pz = np.sqrt(np.maximum(0.0, 1.0 - pd))
    plam = np.maximum(0.0, px * -0.6 + py * -0.3 + pz * 0.74)
    pv = 0.08 + 0.92 * plam
    pb = (py + 1.0) * 5.0
    band = (pb - np.floor(pb)) < 0.08
    pk = np.where(band, 0.75, 1.0)
    R = np.where(disc, 0.25 * pv * pk, R)
    G = np.where(disc, 0.55 * pv * pk, G)
    B = np.where(disc, 0.75 * pv * pk, B)
    ty = (Y - 0.36) - (X - 0.72) * a * 0.18
    rx = (X - 0.72) * a / (rp * 1.9)
    ry = ty / (rp * 0.38)
    rr = rx * rx + ry * ry
    ring = (np.abs(rr - 1.0) < 0.12) & (~disc | (ty > 0.0))
    R = np.where(ring, 0.44, R)
    G = np.where(ring, 0.68, G)
    B = np.where(ring, 0.8, B)
    # stars (above the half line, fading towards it, not over the planet)
    star = (_h01(xi, yi, 7) < 0.004) & (Y < 0.5) & ~disc
    tw = (0.5 + 0.5 * _h01(xi * 31 + yi, np.full((h, w), f), 11)) * (1.0 - Y / 0.5)
    R = np.where(star, R + tw * 0.8, R)
    G = np.where(star, G + tw * 0.9, G)
    B = np.where(star, B + tw, B)
    # hills, dark blue with a cyan rim
    hy = HZ - 0.08 * (0.5 + 0.5 * _psin(X * _TWO_PI * 1.5 + 1.0)) - 0.04 * (0.5 + 0.5 * _psin(X * _TWO_PI * 4.0 + 2.5))
    hill = (Y > hy) & (Y < HZ)
    hs = (HZ - Y) / 0.12
    R = np.where(hill, 0.02 + 0.03 * hs, R)
    G = np.where(hill, 0.05 + 0.05 * hs, G)
    B = np.where(hill, 0.10 + 0.08 * hs, B)
    rim = hill & (Y < hy + 0.006)
    R = np.where(rim, 0.3, R)
    G = np.where(rim, 0.9, G)
    B = np.where(rim, 1.0, B)
    # ground: a cyan wireframe grid rolling towards the viewer, fading into the distance
    gnd = Y >= HZ
    gt = np.clip((Y - HZ) / (1.0 - HZ), 0.0, 1.0)
    z = 1.0 / (np.maximum(Y - HZ, 0.0) + 0.02)
    vz = z * 0.15 + u
    fz = vz - np.floor(vz)
    vx = (X - 0.5) * z * 0.6 + 0.5
    fx = vx - np.floor(vx)
    line = gnd & ((fz < np.minimum(0.0009 * z * z, 0.45)) | (np.abs(fx - 0.5) < np.minimum(0.0018 * z, 0.45)))
    lf = 0.35 + 0.65 * gt
    R = np.where(gnd, 0.01 + (0.02 - 0.01) * gt, R)
    G = np.where(gnd, 0.03 + (0.07 - 0.03) * gt, G)
    B = np.where(gnd, 0.07 + (0.14 - 0.07) * gt, B)
    R = np.where(line, 0.25 * lf, R)
    G = np.where(line, 0.85 * lf, G)
    B = np.where(line, 1.0 * lf, B)
    # the ball's shadow
    bx = 0.15 + 0.7 * _pp((u * 2.0) % 2.0)
    bounce = abs(float(_psin(np.array(_TWO_PI * 2.0 * u))))
    by = 0.52 - 0.25 * bounce
    sd = ((X - bx) * a / 0.11) * ((X - bx) * a / 0.11) + ((Y - 0.66) / 0.03) * ((Y - 0.66) / 0.03)
    shade = gnd & (sd < 1.0)
    dark = 1.0 - 0.5 * (1.0 - sd) * (1.0 - 0.6 * bounce)
    R = np.where(shade, R * dark, R)
    G = np.where(shade, G * dark, G)
    B = np.where(shade, B * dark, B)
    # the tower: dark steel, a cyan edge, blinking cyan windows
    tower = (X >= 0.08) & (X < 0.16) & (Y >= 0.30) & (Y < HZ)
    edge = tower & ((X < 0.083) | (X >= 0.157) | (Y < 0.304))
    wx = (X - 0.08) / 0.08 * 4.0
    wy = (Y - 0.30) / 0.32 * 10.0
    fwx = wx - np.floor(wx)
    fwy = wy - np.floor(wy)
    cell = np.floor(wx) + np.floor(wy) * 4.0
    lit = _h01(cell.astype(np.int64), np.full((h, w), int(math.floor(u * 8.0))), 23) < 0.45
    win = tower & (fwx > 0.25) & (fwx < 0.75) & (fwy > 0.3) & (fwy < 0.7) & lit
    R = np.where(tower, 0.03, R)
    G = np.where(tower, 0.05, G)
    B = np.where(tower, 0.09, B)
    R = np.where(edge, 0.2, R)
    G = np.where(edge, 0.6, G)
    B = np.where(edge, 0.8, B)
    R = np.where(win, 0.45, R)
    G = np.where(win, 0.9, G)
    B = np.where(win, 1.0, B)
    # the ball: a blue chrome sphere with latitude and meridian lines
    r = 0.09
    nx = (X - bx) * a / r
    ny = (Y - by) / r
    d2 = nx * nx + ny * ny
    ball = d2 < 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - d2))
    lam = np.maximum(0.0, nx * -0.45 + ny * -0.55 + nz * 0.70)
    spec = lam * lam
    spec = spec * spec
    spec = spec * spec
    spec = spec * spec
    bl = (ny + 1.0) * 3.0
    mr = np.abs(nx / np.sqrt(np.maximum(1.0 - ny * ny, 1e-6)))
    grid = ((bl - np.floor(bl)) < 0.07) | (mr < 0.05) | (np.abs(mr - 0.7) < 0.05)
    gl = 0.4 + 0.6 * lam
    R = np.where(ball, np.where(grid, 0.6 * gl, 0.15 * (0.2 + 0.8 * lam) + spec * 0.7), R)
    G = np.where(ball, np.where(grid, 0.95 * gl, 0.45 * (0.2 + 0.8 * lam) + spec * 0.7), G)
    B = np.where(ball, np.where(grid, 1.0 * gl, 0.85 * (0.2 + 0.8 * lam) + spec * 0.7), B)
    # the colour strip in a cyan HUD frame
    frame_ = (X >= 0.594) & (X < 0.966) & (Y >= 0.872) & (Y < 0.958)
    R = np.where(frame_, 0.3, R)
    G = np.where(frame_, 0.85, G)
    B = np.where(frame_, 1.0, B)
    inner = (X >= 0.597) & (X < 0.963) & (Y >= 0.876) & (Y < 0.954)
    R = np.where(inner, 0.01, R)
    G = np.where(inner, 0.03, G)
    B = np.where(inner, 0.07, B)
    strip = (X >= 0.6) & (X < 0.96) & (Y >= 0.88) & (Y < 0.95)
    ci = np.clip(np.floor((X - 0.6) / 0.045), 0, 7).astype(np.int64)
    sc = np.asarray(SAMPLE_STRIP, dtype=np.float64)[ci]
    R = np.where(strip, sc[..., 0], R)
    G = np.where(strip, sc[..., 1], G)
    B = np.where(strip, sc[..., 2], B)
    # HUD corner brackets
    mn = min(h, w)
    M = int(math.floor(mn * 0.04))
    L = int(math.floor(mn * 0.08))
    xr = (w - 1) - xi
    yb = (h - 1) - yi
    xe = np.minimum(xi, xr)
    ye = np.minimum(yi, yb)
    br = ((ye == M) & (xe >= M) & (xe < M + L)) | ((xe == M) & (ye >= M) & (ye < M + L))
    R = np.where(br, 0.35, R)
    G = np.where(br, 0.85, G)
    B = np.where(br, 1.0, B)
    # light scanlines: every second row 10 % darker -- the colour strip keeps its exact colours
    sl = np.where((yi % 2 == 1) & ~strip, 0.9, 1.0)
    R = R * sl
    G = G * sl
    B = B * sl
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def sample_clip(n, h=SAMPLE_H, w=SAMPLE_W):
    n = max(int(n), 1)
    return np.stack([sample_frame(i, n, h, w) for i in range(n)], axis=0)


# ============================================================================= v1237: more sample clips
# Five procedural clips to switch between (no files, nothing to download): the synthwave scene of v1236,
# a pixel sprite walk on a tile map, a portrait (skin, eyes, a blink), a broadcast test card with a
# sweeping hand, and drifting clouds (gradients for banding). Mirrored op for op in ph_fx_core.js.

SAMPLE_KINDS = ["synthwave", "pixel sprite", "portrait", "test card", "clouds", "noir", "film test, black and white", "film test, colour"]   # v1685: + the last two


def _ell(X, Y, a, cx, cy, rx, ry):
    """squared normalised distance to an ellipse centre (1.0 on the rim)."""
    dx = (X - cx) * a / rx
    dy = (Y - cy) / ry
    return dx * dx + dy * dy


def _paint(R, G, B, m, c):
    return np.where(m, c[0], R), np.where(m, c[1], G), np.where(m, c[2], B)


def sample_sprite(f, n, h, w):
    u = f / float(n)
    cell = max(1, int(math.floor(min(h, w) / 60.0)))
    cw, ch = (w + cell - 1) // cell, (h + cell - 1) // cell
    cx = np.broadcast_to(np.arange(cw)[None, :], (ch, cw))
    cy = np.broadcast_to(np.arange(ch)[:, None], (ch, cw))
    hz = int(math.floor(ch * 0.55))
    R = np.full((ch, cw), 0.45)
    G = np.full((ch, cw), 0.70)
    B = np.full((ch, cw), 0.95)
    # tiles below the horizon, two greens in a checker of 6
    tile = ((cx // 6) + (cy // 6)) % 2 == 0
    gnd = cy >= hz
    R, G, B = _paint(R, G, B, gnd & tile, (0.36, 0.62, 0.30))
    R, G, B = _paint(R, G, B, gnd & ~tile, (0.30, 0.52, 0.26))
    R, G, B = _paint(R, G, B, cy == hz, (0.16, 0.30, 0.14))
    # a pixel cloud drifting (wraps)
    ox = int(math.floor(u * (cw + 20))) - 10
    cxx = (cx - ox) % (cw + 20)
    cloud = ((cxx >= 0) & (cxx < 14) & (cy >= 6) & (cy < 10)) | ((cxx >= 3) & (cxx < 11) & (cy >= 4) & (cy < 6))
    R, G, B = _paint(R, G, B, cloud, (1.0, 1.0, 1.0))
    # four blocks hanging in the sky
    for i in range(4):
        bx = int(cw * 0.3) + i * 7
        blk = (cx >= bx) & (cx < bx + 6) & (cy >= hz - 18) & (cy < hz - 12)
        inner = (cx > bx) & (cx < bx + 5) & (cy > hz - 18) & (cy < hz - 13)
        R, G, B = _paint(R, G, B, blk, (0.1, 0.08, 0.05))
        R, G, B = _paint(R, G, B, inner, (0.95, 0.6, 0.15) if i % 2 == 0 else (0.75, 0.42, 0.1))
    # the coin spinning (its width follows the cosine)
    hw = abs(float(_pcos(np.array(_TWO_PI * u)))) * 3.0 + 1.0
    ccx, ccy = int(cw * 0.75), hz - 9
    cd = ((cx - ccx) / hw) * ((cx - ccx) / hw) + ((cy - ccy) / 3.5) * ((cy - ccy) / 3.5)
    R, G, B = _paint(R, G, B, cd < 1.0, (0.95, 0.8, 0.2))
    R, G, B = _paint(R, G, B, (cd < 1.0) & (cd > 0.55), (0.7, 0.5, 0.1))
    # the walker: a 6-wide body, head, legs that alternate every eighth of the loop (wraps across)
    px = int(math.floor(u * (cw + 14))) - 7
    step = int(math.floor(u * 8.0)) % 2
    sx = cx - px
    body = (sx >= 0) & (sx < 6) & (cy >= hz - 9) & (cy < hz - 2)
    head = (sx >= 0) & (sx < 6) & (cy >= hz - 14) & (cy < hz - 9)
    hair = (sx >= 0) & (sx < 6) & (cy == hz - 14)
    eye = ((sx == 1) | (sx == 4)) & (cy == hz - 12)
    legA = (sx >= (1 if step == 0 else 0)) & (sx < (3 if step == 0 else 2)) & (cy >= hz - 2) & (cy < hz)
    legB = (sx >= (3 if step == 0 else 4)) & (sx < (5 if step == 0 else 6)) & (cy >= hz - 2) & (cy < hz)
    outline = (sx >= -1) & (sx < 7) & (cy >= hz - 15) & (cy < hz + 1) & ~(body | head | legA | legB) & (
        np.roll(body | head, 1, axis=1) | np.roll(body | head, -1, axis=1) | np.roll(body | head | legA | legB, 1, axis=0) | np.roll(body | head, -1, axis=0))
    R, G, B = _paint(R, G, B, outline, (0.05, 0.05, 0.08))
    R, G, B = _paint(R, G, B, body, (0.2, 0.35, 0.8))
    R, G, B = _paint(R, G, B, head, (0.95, 0.8, 0.65))
    R, G, B = _paint(R, G, B, hair, (0.4, 0.22, 0.1))
    R, G, B = _paint(R, G, B, eye, (0.05, 0.05, 0.08))
    R, G, B = _paint(R, G, B, legA | legB, (0.5, 0.3, 0.15))
    out = np.stack([R, G, B], axis=-1)
    out = np.repeat(np.repeat(out, cell, axis=0), cell, axis=1)[:h, :w]
    return out


def sample_portrait(f, n, h, w, X, Y, a):
    u = f / float(n)
    t = Y
    R = 0.35 + (0.15 - 0.35) * t
    G = 0.38 + (0.16 - 0.38) * t
    B = 0.45 + (0.20 - 0.45) * t
    spot = np.maximum(0.0, 1.0 - _ell(X, Y, a, 0.5, 0.45, 0.45, 0.5)) * 0.25
    R, G, B = R + spot, G + spot, B + spot
    bob = 0.01 * float(_psin(np.array(_TWO_PI * u)))
    hy = 0.45 + bob
    # shoulders and neck
    sh = _ell(X, Y, a, 0.5, 0.98 + bob, 0.34, 0.22) < 1.0
    R, G, B = _paint(R, G, B, sh, (0.55, 0.15, 0.2))
    neck = (np.abs(X - 0.5) * a < 0.06) & (Y > hy + 0.18) & (Y < hy + 0.36)
    R, G, B = _paint(R, G, B, neck, (0.82, 0.64, 0.52))
    # the head, shaded like a ball
    nx = (X - 0.5) * a / 0.17
    ny = (Y - hy) / 0.24
    d2 = nx * nx + ny * ny
    face = d2 < 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - d2))
    lam = np.maximum(0.0, nx * -0.4 + ny * -0.5 + nz * 0.77)
    spec = lam * lam
    spec = spec * spec
    spec = spec * spec
    skin = (0.93, 0.75, 0.62)
    R = np.where(face, skin[0] * (0.45 + 0.55 * lam) + spec * 0.25, R)
    G = np.where(face, skin[1] * (0.45 + 0.55 * lam) + spec * 0.25, G)
    B = np.where(face, skin[2] * (0.45 + 0.55 * lam) + spec * 0.25, B)
    # cheeks
    for sgn in (-1.0, 1.0):
        ck = np.maximum(0.0, 1.0 - _ell(X, Y, a, 0.5 + sgn * 0.09, hy + 0.07, 0.06, 0.04)) * 0.1
        R = np.where(face, R + ck, R)
    # nose shadow (the right half), mouth, brows
    nose = (_ell(X, Y, a, 0.5, hy + 0.07, 0.013, 0.03) < 1.0) & (X > 0.5)
    R, G, B = np.where(nose, R * 0.85, R), np.where(nose, G * 0.8, G), np.where(nose, B * 0.8, B)
    mouth = _ell(X, Y, a, 0.5, hy + 0.15, 0.045, 0.012) < 1.0
    R, G, B = _paint(R, G, B, mouth, (0.7, 0.3, 0.3))
    # hair: the upper cap and the sides
    hair = (_ell(X, Y, a, 0.5, hy - 0.08, 0.19, 0.2) < 1.0) & ((Y < hy - 0.12) | (np.abs(X - 0.5) * a > 0.145)) & (Y < hy + 0.05)
    R, G, B = _paint(R, G, B, hair, (0.2, 0.12, 0.08))
    hl = hair & (_ell(X, Y, a, 0.47, hy - 0.2, 0.08, 0.03) < 1.0)
    R, G, B = _paint(R, G, B, hl, (0.35, 0.22, 0.14))
    # eyes with a blink in the second half of the loop
    blink = 0.15 if (u >= 0.5 and u < 0.56) else 1.0
    for sgn in (-1.0, 1.0):
        ex = 0.5 + sgn * 0.065
        white = _ell(X, Y, a, ex, hy - 0.02, 0.03, 0.016 * blink) < 1.0
        R, G, B = _paint(R, G, B, white, (0.97, 0.97, 0.95))
        iris = white & (_ell(X, Y, a, ex, hy - 0.02, 0.014, 0.014) < 1.0)
        R, G, B = _paint(R, G, B, iris, (0.3, 0.5, 0.6))
        pupil = white & (_ell(X, Y, a, ex, hy - 0.02, 0.006, 0.006) < 1.0)
        R, G, B = _paint(R, G, B, pupil, (0.05, 0.05, 0.05))
        brow = (np.abs((X - ex) * a) < 0.038) & (Y > hy - 0.065) & (Y < hy - 0.055)
        R, G, B = _paint(R, G, B, brow, (0.2, 0.12, 0.08))
    return R, G, B


def sample_noir(f, n, h, w, X, Y, a):
    """v1613: black and white, film noir -- a dark wall with the slatted light of a venetian blind falling across
    it (the slats sway a little), a man in a hat as a black silhouette in front, a soft vignette. Grey only."""
    u = f / float(n)
    L = 0.08 + 0.05 * (1.0 - Y)
    L = L + 0.07 * np.maximum(0.0, 1.0 - _ell(X, Y, a, 0.38, 0.35, 0.55, 0.65))
    q = X - 0.25 * Y
    patch = (q > 0.12) & (q < 0.58) & (Y > 0.04) & (Y < 0.86)
    sway = 0.006 * float(_psin(np.array(_TWO_PI * u)))
    v = (Y + 0.22 * X + sway) * 19.0
    slat = (v - np.floor(v)) < 0.48
    lit = 0.66 * (1.0 - 0.45 * Y)
    L = np.where(patch & slat, L + lit, L)
    L = np.where(Y > 0.88, L * 0.55, L)
    hy = 0.42 + 0.004 * float(_psin(np.array(_TWO_PI * u + 1.0)))
    dx = np.abs(X - 0.68) * a
    crown = (dx < 0.036 + 0.12 * (Y - (hy - 0.18))) & (Y > hy - 0.18) & (Y < hy - 0.11) & ~(_ell(X, Y, a, 0.68, hy - 0.18, 0.014, 0.007) < 1.0)
    brim = _ell(X, Y, a, 0.68, hy - 0.108, 0.115, 0.014) < 1.0
    head = _ell(X, Y, a, 0.68, hy - 0.055, 0.04, 0.062) < 1.0
    neck = (dx < 0.024) & (Y > hy - 0.01) & (Y < hy + 0.05)
    t = np.clip((Y - (hy + 0.04)) / 0.075, 0.0, 1.0)
    coat = (Y > hy + 0.04) & (dx < 0.045 + 0.085 * (1.0 - (1.0 - t) * (1.0 - t)) + 0.06 * np.maximum(0.0, Y - (hy + 0.2)))
    man = crown | brim | head | neck | coat
    L = np.where(man, 0.02, L)
    d2 = np.minimum(1.0, _ell(X, Y, a, 0.5, 0.5, 0.78, 0.72))
    L = L * (1.0 - 0.45 * d2)
    return L, L, L


TEST_BARS = ((0.75, 0.75, 0.75), (0.75, 0.75, 0.0), (0.0, 0.75, 0.75), (0.0, 0.75, 0.0), (0.75, 0.0, 0.75), (0.75, 0.0, 0.0), (0.0, 0.0, 0.75))


def sample_testcard(f, n, h, w, X, Y, a, xi, yi):
    u = f / float(n)
    bi = np.clip(np.floor(X * 7.0), 0, 6).astype(np.int64)
    bars = np.asarray(TEST_BARS, dtype=np.float64)[bi]
    R, G, B = bars[..., 0].copy(), bars[..., 1].copy(), bars[..., 2].copy()
    wedge = (Y >= 0.6) & (Y < 0.72)
    v = np.floor(X * 11.0) / 10.0
    v = np.minimum(v, 1.0)
    R, G, B = np.where(wedge, v, R), np.where(wedge, v, G), np.where(wedge, v, B)
    ramp = (Y >= 0.72) & (Y < 0.84)
    R, G, B = np.where(ramp, X, R), np.where(ramp, X, G), np.where(ramp, X, B)
    fine = Y >= 0.84
    k = np.clip(np.floor(X * 4.0), 0, 3).astype(np.int64) + 1
    on = ((xi // k) % 2) == 0
    fv = np.where(on, 1.0, 0.0)
    R, G, B = np.where(fine, fv, R), np.where(fine, fv, G), np.where(fine, fv, B)
    # the ring, the crosshair and the sweeping hand are drawn by inversion
    dx = (X - 0.5) * a
    dy = Y - 0.5
    d = np.sqrt(dx * dx + dy * dy)
    ring = np.abs(d - 0.3) < 0.006
    cross = ((xi == w // 2) | (yi == h // 2)) & (d < 0.3)
    ang = _TWO_PI * u
    hx, hy = float(_pcos(np.array(ang))), float(_psin(np.array(ang)))
    hand = (np.abs(dx * hy - dy * hx) < 0.005) & ((dx * hx + dy * hy) > 0.0) & (d < 0.3)
    inv = ring | cross | hand
    return np.where(inv, 1.0 - R, R), np.where(inv, 1.0 - G, G), np.where(inv, 1.0 - B, B)


def sample_clouds(f, n, h, w, Y):
    sc = max(h, w) * 0.5
    v = (loop_noise(h, w, sc, 2.0, f, n, 41) + loop_noise(h, w, sc * 0.4, 2.0, f, n, 42) * 0.5
         + loop_noise(h, w, sc * 0.16, 2.0, f, n, 43) * 0.25) / 1.75
    t = np.clip((v - 0.35) / 0.4, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    dim = 0.75 + 0.25 * Y
    R = (0.1 + (1.0 - 0.1) * t) * dim
    G = (0.2 + (1.0 - 0.2) * t) * dim
    B = (0.5 + (1.0 - 0.5) * t) * dim
    return R, G, B


# v1685: the two quiet pictures film wear is judged on
WEAR_BW, WEAR_COLOUR = "film test, black and white", "film test, colour"
# far to near: (ridge height, how much it rises and falls, waves over the picture's height, noise seed, how soft its
# line is, its tone at the ridge, its tone in the mist below it, how deep that mist lies)
WEAR_HILLS_BW = ((0.47, 0.050, 1.1, 61, 0.030, (0.300,) * 3, (0.330,) * 3, 0.16),
                 (0.57, 0.060, 0.8, 71, 0.022, (0.262,) * 3, (0.300,) * 3, 0.17),
                 (0.70, 0.050, 0.6, 81, 0.024, (0.215,) * 3, (0.250,) * 3, 0.20),
                 (0.88, 0.045, 0.6, 91, 0.022, (0.180,) * 3, (0.170,) * 3, 0.20))
WEAR_HILLS_COLOUR = ((0.50, 0.040, 1.2, 62, 0.022, (0.640, 0.500, 0.450), (0.720, 0.570, 0.480), 0.13),
                     (0.58, 0.055, 0.9, 72, 0.021, (0.500, 0.405, 0.395), (0.610, 0.490, 0.440), 0.15),
                     (0.69, 0.060, 0.7, 82, 0.022, (0.345, 0.300, 0.315), (0.445, 0.380, 0.370), 0.17),
                     (0.87, 0.050, 0.6, 92, 0.020, (0.245, 0.222, 0.240), (0.215, 0.198, 0.215), 0.18))


WEAR_GRAIN = 2.7 / 255.0      # v1686: a standing grain of about one grey level: without it a video encoder makes steps (rings) of the smooth sky


def _wave1(t, seed):
    """value noise along a line, 0..1 (t >= 0)."""
    i = np.floor(t)
    f = t - i
    s = f * f * (3.0 - 2.0 * f)
    k = i.astype(np.int64)
    a = (_hash_u32(k, np.zeros_like(k), seed) & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0
    b = (_hash_u32(k + 1, np.zeros_like(k), seed) & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0
    return a + (b - a) * s


def _soft(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sample_wear(f, n, h, w, X, Y, a, colour):
    """v1685 (Frank: "all the attention on the imperfections"): hills in the morning mist, tones as a photograph has
    them, hardly an outline -- just enough to see the picture jump. Black and white: charcoal on charcoal, the
    sun pale behind the fog. Colour: the sun coming up behind the hills. Nothing moves but the mist and the light,
    both very slowly. Mid tones throughout, so light and dark marks both show."""
    u = f / float(n)
    br = float(_psin(np.array(_TWO_PI * u)))
    x = X * a + 3.0
    mist = loop_noise(h, w, max(h, w) * 0.45, 0.4, f, n, 51) - 0.5
    if colour:
        sx, sy = 0.64 * a, 0.455
        dx, dy = X * a - sx, Y - sy
        d2 = dx * dx + dy * dy
        t = _soft(Y / 0.52)
        up = np.minimum(1.0, Y / 0.30)
        C = [c0 + (c1 - c0) * up + (c2 - c1) * t * t for c0, c1, c2 in ((0.300, 0.520, 0.800), (0.360, 0.470, 0.610), (0.450, 0.480, 0.470))]
        glow = (0.30 + 0.012 * br) / (1.0 + d2 / 0.020)
        wide = 0.10 / (1.0 + d2 / 0.16)
        disc = 0.34 * _soft((0.034 - np.sqrt(d2)) / 0.012 + 0.5)
        C = [c + glow * g + wide * k + disc * q for c, g, k, q in zip(C, (0.55, 0.42, 0.22), (1.0, 0.70, 0.40), (0.50, 0.62, 0.62))]
        C = [c + 0.045 * mist for c in C]
        hills = WEAR_HILLS_COLOUR
    else:
        dx, dy = (X - 0.36) * a, Y - 0.375
        d2 = dx * dx + dy * dy
        L = 0.300 + 0.070 * _soft(Y / 0.5) + (0.045 + 0.002 * br) / (1.0 + d2 / 0.045) + 0.040 * mist
        L = L + 0.050 * _soft((0.036 - np.sqrt(d2)) / 0.016 + 0.5)      # the sun, pale behind the fog
        C = [L, L, L]
        hills = WEAR_HILLS_BW
    for j, (y0, amp, fr, sd, so, top, low, deep) in enumerate(hills):
        r = (_wave1(x * fr, sd) - 0.5) * 1.5 + (_wave1(x * fr * 2.7, sd + 1) - 0.5) * 0.5 + (_wave1(x * fr * 7.3, sd + 2) - 0.5) * 0.16 + ((_wave1(x * 19.0, sd + 3) - 0.5) * 0.030 + (_wave1(x * 53.0, sd + 4) - 0.5) * 0.016) * j
        q = Y - (y0 - amp * r)
        m = _soft(q / so + 0.5)
        k = _soft(q / deep)
        if colour:
            lit = (0.10 - 0.02 * j) / (1.0 + dx * dx / 0.12) * (1.0 - k)      # the sun catches the ridges below it
            C = [c + (tp + (lo - tp) * k + lit * g + 0.03 * mist - c) * m for c, tp, lo, g in zip(C, top, low, (1.0, 0.62, 0.30))]
        else:
            C = [c + (tp + (lo - tp) * k + 0.025 * mist - c) * m for c, tp, lo in zip(C, top, low)]
    vg = 1.0 - (0.20 if colour else 0.28) * np.minimum(1.0, _ell(X, Y, a, 0.5, 0.48, 0.95, 0.85))
    xi = np.broadcast_to(np.arange(w)[None, :], (h, w))
    yi = np.broadcast_to(np.arange(h)[:, None], (h, w))
    di = ((_hash_u32(xi, yi, 57) & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0 + (_hash_u32(xi, yi, 58) & np.uint32(0xFFFFFF)).astype(np.float64) / 16777216.0 - 1.0) * WEAR_GRAIN
    return tuple(c * vg + di for c in C)


_sample_synthwave = sample_frame


def sample_frame(frame, n, h=SAMPLE_H, w=SAMPLE_W, kind="synthwave"):
    """One frame (h, w, 3) float64 0..1 of the sample clip `kind`; n frames make the loop (n <= 0: 24)."""
    if kind not in SAMPLE_KINDS or kind == "synthwave":
        return _sample_synthwave(frame, n, h, w)
    n = int(n) if int(n) > 0 else 24
    f = int(frame) % n
    h, w = int(h), int(w)
    if kind == "pixel sprite":
        return np.clip(sample_sprite(f, n, h, w), 0.0, 1.0)
    a = w / float(h)
    X = np.broadcast_to((np.arange(w, dtype=np.float64) / float(max(w - 1, 1)))[None, :], (h, w))
    Y = np.broadcast_to((np.arange(h, dtype=np.float64) / float(max(h - 1, 1)))[:, None], (h, w))
    if kind == "portrait":
        R, G, B = sample_portrait(f, n, h, w, X, Y, a)
    elif kind == "noir":
        R, G, B = sample_noir(f, n, h, w, X, Y, a)
    elif kind in (WEAR_BW, WEAR_COLOUR):
        R, G, B = sample_wear(f, n, h, w, X, Y, a, kind == WEAR_COLOUR)
    elif kind == "test card":
        xi = np.broadcast_to(np.arange(w)[None, :], (h, w))
        yi = np.broadcast_to(np.arange(h)[:, None], (h, w))
        R, G, B = sample_testcard(f, n, h, w, X, Y, a, xi, yi)
    else:
        R, G, B = sample_clouds(f, n, h, w, Y)
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def sample_clip(n, h=SAMPLE_H, w=SAMPLE_W, kind="synthwave"):
    n = max(int(n), 1)
    return np.stack([sample_frame(i, n, h, w, kind) for i in range(n)], axis=0)


# ============================================================================= v1238: FX Region (an animated mask)
# A mask becomes a mask batch: moved, scaled, rotated, feathered frame by frame -- by its own loop motion
# (drift, pulse) and by tracks. Python only (the pane mixes the run's preview, nothing to mirror).

R_DEFAULTS = {
    "region_x": 0.0, "region_y": 0.0, "region_scale": 1.0, "region_angle": 0.0, "region_feather": 0.0,
    "drift_x": 0.0, "drift_y": 0.0, "pulse": 0.0, "invert": False, "frames": 24,
}
R_FIELDS = list(R_DEFAULTS.keys())
R_NUMERIC = ["region_x", "region_y", "region_scale", "region_angle", "region_feather", "drift_x", "drift_y", "pulse"]
TRACK_PARAMS = TRACK_PARAMS + R_NUMERIC


def r_sanitize(d):
    out = dict(R_DEFAULTS)
    src = d or {}
    for k in R_FIELDS:
        if k in src:
            try:
                out[k] = bool(src[k]) if k == "invert" else (int(src[k]) if k == "frames" else float(src[k]))
            except (TypeError, ValueError):
                pass
    out["frames"] = int(min(max(out["frames"], 1), 4096))
    out["region_scale"] = float(min(max(out["region_scale"], 0.01), 16.0))
    out["region_feather"] = float(min(max(out["region_feather"], 0.0), 256.0))
    out["pulse"] = float(min(max(out["pulse"], 0.0), 4.0))
    return out


def mask_centre(m):
    """Centre of the mask's bounding box (y, x); the picture's centre when the mask is empty."""
    ys, xs = np.nonzero(m > 0.5)
    if len(ys) == 0:
        return (m.shape[0] - 1) / 2.0, (m.shape[1] - 1) / 2.0
    return (float(ys.min()) + float(ys.max())) / 2.0, (float(xs.min()) + float(xs.max())) / 2.0


def region_frame(m, st, frame):
    """One frame (h, w) of the region: the mask moved by region_x/y (+ drift, ping-pong once per loop),
    scaled by region_scale (+ pulse, a sine once per loop), rotated by region_angle around its own centre,
    feathered by region_feather px, inverted on request."""
    m = np.asarray(m, dtype=np.float64)
    h, w = m.shape
    n = max(int(st["frames"]), 1)
    f = int(frame) % n
    u = f / float(n)
    pp = (u * 2.0) % 2.0
    pp = pp if pp < 1.0 else 2.0 - pp
    dx = float(st["region_x"]) + float(st["drift_x"]) * pp
    dy = float(st["region_y"]) + float(st["drift_y"]) * pp
    sc = float(st["region_scale"]) * (1.0 + float(st["pulse"]) * 0.5 * (1.0 + float(_psin(np.array(_TWO_PI * u - _PI / 2.0)))))
    sc = max(sc, 0.01)
    ang = math.radians(float(st["region_angle"]))
    cy, cx = mask_centre(m)
    yy = np.arange(h, dtype=np.float64)[:, None] - (cy + dy)
    xx = np.arange(w, dtype=np.float64)[None, :] - (cx + dx)
    ca, sa = math.cos(ang), math.sin(ang)
    # inverse map: where does the output pixel come from in the source mask
    sx = (xx * ca + yy * sa) / sc + cx
    sy = (-xx * sa + yy * ca) / sc + cy
    out = _bilinear(m[..., None], np.broadcast_to(sy, (h, w)), np.broadcast_to(sx, (h, w)))[..., 0]
    # outside the source: nothing (replicated edges would smear the border)
    inside = (sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5)
    out = np.where(inside, out, 0.0)
    fe = float(st["region_feather"])
    if fe > 0.0:
        out = blur(out[..., None], fe)[..., 0]
    if st["invert"]:
        out = 1.0 - out
    return np.clip(out, 0.0, 1.0)


def region_frames(m, st, tracks=None):
    st = r_sanitize(st)
    n = int(st["frames"])
    tracked = bool(tracks and isinstance(tracks, dict) and tracks.get("tracks"))
    return np.stack([region_frame(m, apply_tracks(st, tracks, i) if tracked else st, i) for i in range(n)], axis=0)


def mask_mix(src, out, m):
    """out inside the mask, src outside (m: (h, w) in 0..1)."""
    a = np.asarray(m, dtype=np.float64)[..., None]
    return src * (1.0 - a) + out * a
