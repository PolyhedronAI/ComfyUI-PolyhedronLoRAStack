// Polyhedron FX -- the browser half of nodes/ph_fx_core.py (v1230).
// Every function mirrors its python twin OP FOR OP so the in-node preview shows what the run
// will produce; guard test_v1230_fx_dither drives both on the same picture and counts the
// pixels that differ. Error diffusion runs here as a plain raster scan -- the python wavefront
// computes exactly that order of dependency. Tables (HARDWARE, DIFFUSION, BLUE_NOISE_64) are
// copies of the python ones; the guard holds them equal.

export const HARDWARE = {
    "mono (black / white)": "000000 FFFFFF",
    "Game Boy (green)": "081820 346856 88C070 E0F8D0",
    "Game Boy (grey)": "000000 555555 AAAAAA FFFFFF",
    "CGA (mode 4, palette 1 high)": "000000 55FFFF FF55FF FFFFFF",
    "CGA / EGA 16": "000000 0000AA 00AA00 00AAAA AA0000 AA00AA AA5500 AAAAAA 555555 5555FF 55FF55 55FFFF FF5555 FF55FF FFFF55 FFFFFF",
    "C64 (Pepto)": "000000 FFFFFF 68372B 70A4B2 6F3D86 588D43 352879 B8C76F 6F4F25 433900 9A6759 444444 6C6C6C 9AD284 6C5EB5 959595",
    "ZX Spectrum": "000000 0000D7 D70000 D700D7 00D700 00D7D7 D7D700 D7D7D7 0000FF FF0000 FF00FF 00FF00 00FFFF FFFF00 FFFFFF",
    "PICO-8": "000000 1D2B53 7E2553 008751 AB5236 5F574F C2C3C7 FFF1E8 FF004D FFA300 FFEC27 00E436 29ADFF 83769C FF77A8 FFCCAA",
    "NES (grey ramp)": "000000 505050 A0A0A0 FCFCFC",
    "amber terminal": "1A0E00 5C3A00 B07800 FFB000",
    "green phosphor": "001A00 004D00 00A000 33FF33",
    "paper and ink": "F4ECD8 1A1A1A",
};

export const DIFFUSION = {
    "floyd-steinberg": [[[0, 1, 7], [1, -1, 3], [1, 0, 5], [1, 1, 1]], 16],
    "false floyd-steinberg": [[[0, 1, 3], [1, 0, 3], [1, 1, 2]], 8],
    "jarvis-judice-ninke": [[[0, 1, 7], [0, 2, 5], [1, -2, 3], [1, -1, 5], [1, 0, 7], [1, 1, 5], [1, 2, 3],
                             [2, -2, 1], [2, -1, 3], [2, 0, 5], [2, 1, 3], [2, 2, 1]], 48],
    "stucki": [[[0, 1, 8], [0, 2, 4], [1, -2, 2], [1, -1, 4], [1, 0, 8], [1, 1, 4], [1, 2, 2],
                [2, -2, 1], [2, -1, 2], [2, 0, 4], [2, 1, 2], [2, 2, 1]], 42],
    "burkes": [[[0, 1, 8], [0, 2, 4], [1, -2, 2], [1, -1, 4], [1, 0, 8], [1, 1, 4], [1, 2, 2]], 32],
    "sierra": [[[0, 1, 5], [0, 2, 3], [1, -2, 2], [1, -1, 4], [1, 0, 5], [1, 1, 4], [1, 2, 2],
                [2, -1, 2], [2, 0, 3], [2, 1, 2]], 32],
    "sierra two-row": [[[0, 1, 4], [0, 2, 3], [1, -2, 1], [1, -1, 2], [1, 0, 3], [1, 1, 2], [1, 2, 1]], 16],
    "sierra lite": [[[0, 1, 2], [1, -1, 1], [1, 0, 1]], 4],
    "atkinson": [[[0, 1, 1], [0, 2, 1], [1, -1, 1], [1, 0, 1], [1, 1, 1], [2, 0, 1]], 8],
    "stevenson-arce": [[[0, 2, 32], [1, -3, 12], [1, -1, 26], [1, 1, 30], [1, 3, 16],
                        [2, -2, 12], [2, 0, 26], [2, 2, 12], [3, -3, 5], [3, -1, 12], [3, 1, 12], [3, 3, 5]], 200],
    "shiau-fan": [[[0, 1, 4], [1, -2, 1], [1, -1, 1], [1, 0, 2]], 8],
    "shiau-fan 2": [[[0, 1, 8], [1, -3, 1], [1, -2, 1], [1, -1, 2], [1, 0, 4]], 16],
    "fan": [[[0, 1, 7], [1, -2, 1], [1, -1, 3], [1, 0, 5]], 16],
    "pigeon": [[[0, 1, 2], [0, 2, 1], [1, -2, 1], [1, -1, 2], [1, 0, 2], [1, 1, 2], [1, 2, 1],
                [2, -1, 1], [2, 0, 1], [2, 1, 1]], 14],
    "simple 2d": [[[0, 1, 1], [1, 0, 1]], 2],
};

export const BLUE_NOISE_64 = [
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
];

// ----------------------------------------------------------------------------- colour helpers

export function luma(r, g, b) { return r * 0.2126 + g * 0.7152 + b * 0.0722; }

function lin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }

export function oklab(r, g, b) {
    const R = lin(r), G = lin(g), B = lin(b);
    const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
    const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
    const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
    return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
}

export function parseHex(text) {
    const out = [];
    for (const tok of String(text || "").replace(/,/g, " ").split(/\s+/)) {
        const t = tok.trim().replace(/^#/, "");
        if (t.length === 6 && /^[0-9a-fA-F]{6}$/.test(t)) out.push([parseInt(t.slice(0, 2), 16), parseInt(t.slice(2, 4), 16), parseInt(t.slice(4, 6), 16)]);
    }
    return out;
}

export function sortByLuma(pal) {
    if (pal.length < 2) return pal;
    return pal.map((c, i) => [luma(c[0] / 255, c[1] / 255, c[2] / 255), i, c]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

export const hexList = (pal) => pal.map((c) => "#" + c.map((v) => v.toString(16).padStart(2, "0").toUpperCase()).join("")).join(" ");

// ----------------------------------------------------------------------------- tables

export const DIFFUSION_NAMES = Object.keys(DIFFUSION);

function bayer(n) {
    let m = [[0]];
    while (m.length < n) {
        const k = m.length, o = [];
        for (let y = 0; y < 2 * k; y++) { o.push(new Array(2 * k)); }
        for (let y = 0; y < k; y++) for (let x = 0; x < k; x++) {
            o[y][x] = 4 * m[y][x]; o[y][x + k] = 4 * m[y][x] + 2; o[y + k][x] = 4 * m[y][x] + 3; o[y + k][x + k] = 4 * m[y][x] + 1;
        }
        m = o;
    }
    const sz = m.length * m.length;
    return m.map((r) => r.map((v) => (v + 0.5) / sz));
}

const CLUSTER4 = [[12, 5, 6, 13], [4, 0, 1, 7], [11, 3, 2, 8], [15, 10, 9, 14]];
const CLUSTER8 = [
    [24, 10, 12, 26, 35, 47, 49, 37], [8, 0, 2, 14, 45, 59, 61, 51], [22, 6, 4, 16, 43, 57, 63, 53], [30, 20, 18, 28, 33, 41, 55, 39],
    [34, 46, 48, 36, 25, 11, 13, 27], [44, 58, 60, 50, 9, 1, 3, 15], [42, 56, 62, 52, 23, 7, 5, 17], [32, 40, 54, 38, 31, 21, 19, 29]];

function blue64() {
    return BLUE_NOISE_64.map((r) => { const o = []; for (let i = 0; i < r.length; i += 3) o.push((parseInt(r.slice(i, i + 3), 16) + 0.5) / 4096); return o; });
}
const seq = (n) => Array.from({ length: n }, (_, i) => i);
export const ORDERED = {
    "bayer 2x2": bayer(2), "bayer 4x4": bayer(4), "bayer 8x8": bayer(8), "bayer 16x16": bayer(16),
    "clustered 4x4": CLUSTER4.map((r) => r.map((v) => (v + 0.5) / 16)),
    "clustered 8x8": CLUSTER8.map((r) => r.map((v) => (v + 0.5) / 64)),
    "blue noise 64": blue64(),
    "lines horizontal": seq(4).map((y) => seq(4).map(() => (y + 0.5) / 4)),
    "lines vertical": seq(4).map(() => seq(4).map((x) => (x + 0.5) / 4)),
    "lines diagonal": seq(4).map((y) => seq(4).map((x) => ((y + x) % 4 + 0.5) / 4)),
    "crosshatch": seq(4).map((y) => seq(4).map((x) => (Math.min(y, x) + 0.5) / 4)),
    "checker": [[0.25, 0.75], [0.75, 0.25]],
};
export const NOISE = ["interleaved gradient", "white noise"];
export const ORDERED_NAMES = Object.keys(ORDERED).concat(NOISE);
export const SCREEN_NAMES = ["dot", "line", "cross", "diamond", "square", "ring", "custom shape"];
export const A_THRESHOLD = "threshold (no dither)";
export const ALGORITHMS = [A_THRESHOLD].concat(ORDERED_NAMES.map((n) => "ordered: " + n), SCREEN_NAMES.map((n) => "halftone: " + n), DIFFUSION_NAMES.map((n) => "diffusion: " + n));
export const COLOUR_MODES = ["luma -> palette", "colour (palette)", "rgb channels"];
export const TIME_MODES = ["still", "shift pattern", "reseed noise", "shift + reseed"];
export const P_DUOTONE = "duotone (colour_a -> colour_b)";
export const P_IMAGE = "from image (colors)";
export const PALETTE_SOURCES = [P_DUOTONE, P_IMAGE].concat(Object.keys(HARDWARE));

export function algoKind(name) {
    if (name === A_THRESHOLD) return ["threshold", null];
    for (const pre of ["ordered", "halftone", "diffusion"]) if (name.startsWith(pre + ": ")) return [pre, name.slice(pre.length + 2)];
    throw new Error("unknown algorithm " + name);
}

// ----------------------------------------------------------------------------- threshold maps (Float64Array h*w)

export function hashU32(x, y, seed) {
    let h = (Math.imul(x >>> 0, 73856093) ^ Math.imul(y >>> 0, 19349663) ^ Math.imul(seed | 0, 83492791)) >>> 0;
    h ^= h >>> 13; h = Math.imul(h, 0x5BD1E995) >>> 0; h ^= h >>> 15;
    return h >>> 0;
}

export function noiseMap(kind, h, w, seed, off) {
    const T = new Float64Array(h * w), oy = off ? off[0] | 0 : 0, ox = off ? off[1] | 0 : 0;
    if (kind === "interleaved gradient") {
        const s = ((seed % 1024) + 1024) % 1024;
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const f0 = 0.06711056 * (x + ox + s) + 0.00583715 * (y + oy + 2 * s);
            const f = f0 - Math.floor(f0);
            const g = 52.9829189 * f;
            T[y * w + x] = g - Math.floor(g);
        }
        return T;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) T[y * w + x] = (hashU32(x + ox, y + oy, seed) & 0xFFFFFF) / 16777216;
    return T;
}

export function orderedMap(key, h, w, off) {
    const M = ORDERED[key], n = M.length, m = M[0].length, T = new Float64Array(h * w);
    const oy = ((off[0] % n) + n) % n, ox = ((off[1] % m) + m) % m;
    for (let y = 0; y < h; y++) { const row = M[(y + oy) % n]; for (let x = 0; x < w; x++) T[y * w + x] = row[(x + ox) % m]; }
    return T;
}

export function screenMap(shape, h, w, cell, angleDeg, phase, tile, tileK) {
    cell = Math.max(Number(cell), 1.0);
    const a = angleDeg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
    const T = new Float64Array(h * w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const xx = x + 0.5, yy = y + 0.5;
        const u = (xx * ca + yy * sa) / cell + phase[0], v = (-xx * sa + yy * ca) / cell + phase[1];
        const fu = u - Math.floor(u) - 0.5, fv = v - Math.floor(v) - 0.5;
        let d;
        if (shape === "dot") d = Math.sqrt(fu * fu + fv * fv) / 0.70710678;
        else if (shape === "line") d = Math.abs(fv) * 2;
        else if (shape === "cross") d = Math.min(Math.abs(fu), Math.abs(fv)) * 2;
        else if (shape === "diamond") d = Math.abs(fu) + Math.abs(fv);
        else if (shape === "square") d = Math.max(Math.abs(fu), Math.abs(fv)) * 2;
        else if (shape === "ring") d = Math.abs(Math.sqrt(fu * fu + fv * fv) / 0.70710678 - 0.5) * 2;
        else if (shape === "custom shape") {
            if (!tile) d = Math.sqrt(fu * fu + fv * fv) / 0.70710678;
            else {
                const k = tileK;
                const iy = Math.min(k - 1, Math.max(0, Math.trunc((fv + 0.5) * k)));
                const ix = Math.min(k - 1, Math.max(0, Math.trunc((fu + 0.5) * k)));
                d = tile[iy * k + ix];
            }
        } else throw new Error(shape);
        T[y * w + x] = Math.min(Math.max(d, 0), 0.999999);
    }
    return T;
}

// ----------------------------------------------------------------------------- quantisers

export class Palette {
    constructor(pal) {
        if (!pal || !pal.length) pal = parseHex(HARDWARE["mono (black / white)"]);
        this.u8 = pal; this.n = pal.length;
        this.rgb = pal.map((c) => [c[0] / 255, c[1] / 255, c[2] / 255]);
        this.lab = this.rgb.map((c) => oklab(c[0], c[1], c[2]));
        this.spacing = 0;
        if (this.n > 1) {
            let acc = 0;
            for (let i = 0; i < this.n; i++) {
                let best = Infinity;
                for (let j = 0; j < this.n; j++) { if (i === j) continue; const d = dist2(this.lab[i], this.lab[j]); if (d < best) best = d; }
                acc += Math.sqrt(best);
            }
            this.spacing = acc / this.n;
        }
    }
    nearest(L, a, b) {
        let bi = 0, bd = Infinity;
        for (let j = 0; j < this.n; j++) { const c = this.lab[j]; const d = (L - c[0]) * (L - c[0]) + (a - c[1]) * (a - c[1]) + (b - c[2]) * (b - c[2]); if (d < bd) { bd = d; bi = j; } }
        return bi;
    }
}
function dist2(p, q) { return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2; }

const clamp01 = (v) => v < 0 ? 0 : v > 1 ? 1 : v;
export function levelOf(v, depth) { const d = Math.max(depth, 2) - 1; return Math.min(Math.max(Math.floor(v * d + 0.5), 0), d); }
export function orderedLevel(v, t, depth, strength) { const d = Math.max(depth, 2) - 1; const tt = 0.5 + (t - 0.5) * strength; return Math.min(Math.max(Math.floor(v * d + tt), 0), d); }

/** Error diffusion over buf (Float64Array h*w*C, in place), in the SAME wavefront order as the
 *  python core (diagonals t = K*y + x; per diagonal: quantise every pixel, then spread tap by tap),
 *  so the floating-point sums land in the same order and the two halves agree bit for bit.
 *  quant(buf, p, C, q) writes the quantised values into q (length C) and returns the index.
 *  Returns Int32Array idx (h*w). */
export function diffuse(buf, h, w, C, taps, div, strength, quant) {
    const idx = new Int32Array(h * w), s = strength / div;
    let K = 1;
    for (const [dy, dx] of taps) if (dy > 0 && -dx + 1 > K) K = -dx + 1;
    const tmax = K * (h - 1) + (w - 1);
    const q = new Float64Array(C), ys = new Int32Array(h), err = new Float64Array(h * C);
    for (let t = 0; t <= tmax; t++) {
        const y0 = Math.max(0, Math.floor((t - (w - 1) + K - 1) / K)), y1 = Math.min(h - 1, Math.floor(t / K));
        if (y1 < y0) continue;
        let n = 0;
        for (let y = y0; y <= y1; y++) {
            const x = t - K * y, p = (y * w + x) * C;
            idx[y * w + x] = quant(buf, p, C, q);
            for (let c = 0; c < C; c++) { err[n * C + c] = (buf[p + c] - q[c]) * s; buf[p + c] = q[c]; }
            ys[n++] = y;
        }
        for (const [dy, dx, wt] of taps) {
            for (let i = 0; i < n; i++) {
                const y = ys[i], yy = y + dy, xx = t - K * y + dx;
                if (yy < h && xx >= 0 && xx < w) { const o = (yy * w + xx) * C; for (let c = 0; c < C; c++) buf[o + c] += err[i * C + c] * wt; }
            }
        }
    }
    return idx;
}

// ----------------------------------------------------------------------------- the pipeline

export const DEFAULTS = {
    algorithm: "ordered: bayer 8x8", pixel_scale: 1, depth: 2, strength: 1.0,
    colour_mode: "luma -> palette", palette_source: "mono (black / white)",
    colour_a: "#1A1A1A", colour_b: "#F4ECD8", colors: 8, palette_shift: 0,
    brightness: 0.0, contrast: 1.0, gamma: 1.0,
    cell_size: 6.0, angle: 45.0, pattern_seed: 0, loop_frames: 0, time_mode: "still",
};
export const FIELDS = Object.keys(DEFAULTS);

export function framePhase(st, frame) {
    const n = st.loop_frames | 0;
    const f = n > 0 ? ((frame % n) + n) % n : frame | 0;
    const shift = st.time_mode === "shift pattern" || st.time_mode === "shift + reseed";
    const reseed = st.time_mode === "reseed noise" || st.time_mode === "shift + reseed";
    const off = shift ? [f, (2 * f) % 7] : [0, 0];
    const seed = (st.pattern_seed | 0) + (reseed ? f : 0);
    const ph = shift && n > 0 ? [f / n, 0] : shift ? [f * 0.125, 0] : [0, 0];
    return [off, seed, ph];
}

export function preGrade(v, brightness, contrast, gamma) {
    let x = clamp01((v - 0.5) * contrast + 0.5 + brightness);
    if (Math.abs(gamma - 1) > 1e-9) x = Math.pow(x, 1 / Math.max(gamma, 1e-6));
    return x;
}

/** rgb Float64Array (H*W*3) -> [Float64Array (h*w*3), h, w] box average by s. */
export function boxDown(rgb, H, W, s) {
    if (s <= 1) return [rgb, H, W];
    const h = Math.floor(H / s), w = Math.floor(W / s);
    if (h < 1 || w < 1) return [rgb, H, W];
    const out = new Float64Array(h * w * 3), inv = 1 / (s * s);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let yy = 0; yy < s; yy++) for (let xx = 0; xx < s; xx++) { const p = ((y * s + yy) * W + x * s + xx) * 3; r += rgb[p]; g += rgb[p + 1]; b += rgb[p + 2]; }
        const o = (y * w + x) * 3; out[o] = r * inv; out[o + 1] = g * inv; out[o + 2] = b * inv;
    }
    return [out, h, w];
}

export function thresholdMap(st, h, w, frame, tile, tileK) {
    const [kind, key] = algoKind(st.algorithm);
    const [off, seed, ph] = framePhase(st, frame);
    if (kind === "ordered") return NOISE.includes(key) ? noiseMap(key, h, w, seed, off) : orderedMap(key, h, w, off);
    if (kind === "halftone") return screenMap(key, h, w, st.cell_size, st.angle, ph, tile, tileK);
    return null;
}

export function paletteLevelIndex(k, depth, n, shift) {
    const d = Math.max(depth, 2) - 1;
    if (n <= 1) return 0;
    const i = Math.floor(k * (n - 1) / d + 0.5);
    return (((i + shift) % n) + n) % n;
}

/** rgb: Float64Array H*W*3 in 0..1 -> Uint8ClampedArray RGBA (H*W*4) at the SOURCE size. */
export function render(rgb, H, W, st, pal, frame, tile, tileK) {
    st = Object.assign({}, DEFAULTS, st || {});
    const pre = new Float64Array(H * W * 3);
    for (let i = 0; i < pre.length; i++) pre[i] = preGrade(rgb[i], st.brightness, st.contrast, st.gamma);
    const s = Math.max(1, st.pixel_scale | 0);
    const [x, h, w] = boxDown(pre, H, W, s);
    const [kind, key] = algoKind(st.algorithm);
    const depth = st.depth | 0, strength = Number(st.strength);
    const T = thresholdMap(st, h, w, frame | 0, tile, tileK);
    const art = new Float64Array(h * w * 3);     // the dithered art grid, rgb 0..1

    if (st.colour_mode === "rgb channels") {
        const d = Math.max(depth, 2) - 1;
        if (kind === "diffusion") {
            const [taps, div] = DIFFUSION[key];
            const buf = Float64Array.from(x);
            diffuse(buf, h, w, 3, taps, div, strength, (b, p, C, q) => { for (let c = 0; c < C; c++) q[c] = levelOf(clamp01(b[p + c]), depth) / d; return 0; });
            art.set(buf);
        } else {
            for (let i = 0; i < h * w; i++) for (let c = 0; c < 3; c++) art[i * 3 + c] = (T ? orderedLevel(x[i * 3 + c], T[i], depth, strength) : levelOf(x[i * 3 + c], depth)) / d;
        }
        return up(art, h, w, s, H, W);
    }
    const P = pal instanceof Palette ? pal : new Palette(pal);
    if (st.colour_mode === "luma -> palette") {
        const k = new Int32Array(h * w);
        if (kind === "diffusion") {
            const [taps, div] = DIFFUSION[key];
            const buf = new Float64Array(h * w);
            for (let i = 0; i < h * w; i++) buf[i] = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
            const d = Math.max(depth, 2) - 1;
            const idx = diffuse(buf, h, w, 1, taps, div, strength, (b, p, C, q) => { const kk = levelOf(clamp01(b[p]), depth); q[0] = kk / d; return kk; });
            k.set(idx);
        } else {
            for (let i = 0; i < h * w; i++) { const L = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); k[i] = T ? orderedLevel(L, T[i], depth, strength) : levelOf(L, depth); }
        }
        for (let i = 0; i < h * w; i++) { const c = P.rgb[paletteLevelIndex(k[i], depth, P.n, st.palette_shift | 0)]; art[i * 3] = c[0]; art[i * 3 + 1] = c[1]; art[i * 3 + 2] = c[2]; }
        return up(art, h, w, s, H, W);
    }
    // colour (palette)
    const lab = new Float64Array(h * w * 3);
    for (let i = 0; i < h * w; i++) { const o = oklab(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); lab[i * 3] = o[0]; lab[i * 3 + 1] = o[1]; lab[i * 3 + 2] = o[2]; }
    let idx;
    if (kind === "diffusion") {
        const [taps, div] = DIFFUSION[key];
        idx = diffuse(lab, h, w, 3, taps, div, strength, (b, p, C, q) => { const j = P.nearest(b[p], b[p + 1], b[p + 2]); const c = P.lab[j]; q[0] = c[0]; q[1] = c[1]; q[2] = c[2]; return j; });
    } else {
        idx = new Int32Array(h * w);
        for (let i = 0; i < h * w; i++) { const amp = T ? (T[i] - 0.5) * strength * P.spacing : 0; idx[i] = P.nearest(lab[i * 3] + amp, lab[i * 3 + 1], lab[i * 3 + 2]); }
    }
    const sh = st.palette_shift | 0;
    for (let i = 0; i < h * w; i++) { const c = P.rgb[(((idx[i] + sh) % P.n) + P.n) % P.n]; art[i * 3] = c[0]; art[i * 3 + 1] = c[1]; art[i * 3 + 2] = c[2]; }
    return up(art, h, w, s, H, W);
}

function up(art, h, w, s, H, W) {
    const out = new Uint8ClampedArray(H * W * 4);
    for (let Y = 0; Y < H; Y++) {
        const y = Math.min(Math.floor(Y / s), h - 1);
        for (let X = 0; X < W; X++) {
            const x = Math.min(Math.floor(X / s), w - 1), p = (y * w + x) * 3, o = (Y * W + X) * 4;
            out[o] = Math.floor(art[p] * 255 + 0.5); out[o + 1] = Math.floor(art[p + 1] * 255 + 0.5); out[o + 2] = Math.floor(art[p + 2] * 255 + 0.5); out[o + 3] = 255;
        }
    }
    return out;
}

/** The palette the preview can resolve on its own (duotone, a machine set); 'from image' and a wired
 *  palette come from the last run (shipped in the ui item). -> [rows, label] or null. */
export function localPalette(st) {
    if (st.palette_source === P_DUOTONE) {
        const a = parseHex(st.colour_a), b = parseHex(st.colour_b);
        return [[a[0] || parseHex(DEFAULTS.colour_a)[0], b[0] || parseHex(DEFAULTS.colour_b)[0]], "duotone"];
    }
    if (st.palette_source === P_IMAGE) return null;
    return [sortByLuma(parseHex(HARDWARE[st.palette_source] || HARDWARE["mono (black / white)"])), st.palette_source];
}

// ============================================================================= E2 (v1231): time
// Parameter tracks, easing and the temporal fields -- mirrors of nodes/ph_fx_core.py.

export const TRACK_PARAMS = ["pixel_scale", "depth", "strength", "palette_shift", "brightness", "contrast", "gamma",
    "cell_size", "angle", "pattern_seed", "amount", "scale", "speed", "density"];
export const EASES = ["linear", "ease in", "ease out", "ease in-out", "hold", "ping-pong", "wrap"];
export const INT_PARAMS = new Set(["pixel_scale", "depth", "palette_shift", "pattern_seed"]);

export function easeU(u, ease) {
    u = Math.min(Math.max(Number(u), 0), 1);
    if (ease === "linear" || ease === "wrap") return u;
    if (ease === "ease in") return u * u;
    if (ease === "ease out") return 1 - (1 - u) * (1 - u);
    if (ease === "ease in-out") return u * u * (3 - 2 * u);
    if (ease === "hold") return u < 0.5 ? 0 : 1;
    if (ease === "ping-pong") return 0.5 - 0.5 * Math.cos(2 * Math.PI * u);
    throw new Error(ease);
}

export function trackValues(n, a, b, ease) {
    n = Math.max(n | 0, 1); a = Number(a); b = Number(b);
    const out = [];
    for (let t = 0; t < n; t++) {
        const u = (ease === "ping-pong" || ease === "wrap") ? t / n : (n > 1 ? t / (n - 1) : 0);
        out.push(a + (b - a) * easeU(u, ease));
    }
    return out;
}

export function makeTracks(n, slots) {
    const tr = {};
    for (const [param, a, b, ease0] of slots) {
        if (!param || param === "none" || !TRACK_PARAMS.includes(param)) continue;
        const ease = EASES.includes(ease0) ? ease0 : "linear";
        tr[param] = trackValues(n, a, b, ease);
    }
    return { frames: Math.max(n | 0, 1), tracks: tr };
}

export function applyTracks(st, tracks, frame) {
    if (!tracks || !tracks.tracks) return st;
    const n = Math.max(tracks.frames | 0, 1);
    const out = Object.assign({}, st);
    for (const [param, vals] of Object.entries(tracks.tracks)) {
        if (!(param in out) || !vals || !vals.length) continue;
        const v = Number(vals[((frame | 0) % Math.min(n, vals.length) + Math.min(n, vals.length)) % Math.min(n, vals.length)]);
        out[param] = INT_PARAMS.has(param) ? Math.round(v) : v;
    }
    return out;
}

// ----------------------------------------------------------------------------- value noise (loopable)

function lattice(ix, iy, seed) { return (hashU32(ix, iy, seed) & 0xFFFFFF) / 16777216; }

export function valueNoise(h, w, scale, ox, oy, seed) {
    scale = Math.max(Number(scale), 1);
    const T = new Float64Array(h * w);
    for (let y = 0; y < h; y++) {
        const yy = (y + oy) / scale, y0f = Math.floor(yy); let fy = yy - y0f; fy = fy * fy * (3 - 2 * fy);
        const y0 = y0f + 4096;
        for (let x = 0; x < w; x++) {
            const xx = (x + ox) / scale, x0f = Math.floor(xx); let fx = xx - x0f; fx = fx * fx * (3 - 2 * fx);
            const x0 = x0f + 4096;
            const a = lattice(x0, y0, seed), b = lattice(x0 + 1, y0, seed), c = lattice(x0, y0 + 1, seed), d = lattice(x0 + 1, y0 + 1, seed);
            const top = a + (b - a) * fx;
            T[y * w + x] = top + ((c + (d - c) * fx) - top) * fy;
        }
    }
    return T;
}

export function loopNoise(h, w, scale, speed, frame, n, seed) {
    let f = Number(frame);
    if (n > 0) {
        f = ((f % n) + n) % n;
        const u = f / n;
        const A = valueNoise(h, w, scale, speed * f, speed * 0.37 * f, seed);
        const B = valueNoise(h, w, scale, speed * (f - n), speed * 0.37 * (f - n), seed);
        const out = new Float64Array(h * w);
        for (let i = 0; i < out.length; i++) out[i] = A[i] * (1 - u) + B[i] * u;
        return out;
    }
    return valueNoise(h, w, scale, speed * f, speed * 0.37 * f, seed);
}

// ----------------------------------------------------------------------------- temporal fields

export const PATTERNS = ["grain", "static", "sparkle", "scanroll", "flicker", "breathe", "drift", "turbulence"];
export const T_MODES = ["add", "multiply"];
export const T_DEFAULTS = { pattern: "turbulence", amount: 0.25, scale: 24.0, speed: 2.0, density: 0.05, loop_frames: 12, pattern_seed: 0, mode: "add" };
export const T_FIELDS = Object.keys(T_DEFAULTS);

export function temporalField(st, h, w, frame) {
    st = Object.assign({}, T_DEFAULTS, st || {});
    const n = st.loop_frames | 0;
    const f = n > 0 ? (((frame | 0) % n) + n) % n : (frame | 0);
    const pat = st.pattern, seed = st.pattern_seed | 0, scale = Math.max(Number(st.scale), 1), speed = Number(st.speed);
    const F = new Float64Array(h * w);
    if (pat === "grain") { const T = noiseMap("white noise", h, w, seed + f, [0, 0]); for (let i = 0; i < F.length; i++) F[i] = T[i] * 2 - 1; return F; }
    if (pat === "static") {
        const s = Math.max(Math.round(scale / 4), 1), hh = Math.ceil(h / s), ww = Math.ceil(w / s);
        const T = noiseMap("white noise", hh, ww, seed + f, [0, 0]);
        for (let y = 0; y < h; y++) { const cy = Math.min(Math.floor(y / s), hh - 1); for (let x = 0; x < w; x++) F[y * w + x] = T[cy * ww + Math.min(Math.floor(x / s), ww - 1)] * 2 - 1; }
        return F;
    }
    if (pat === "sparkle") { const T = noiseMap("white noise", h, w, seed + f, [0, 0]); const d = Number(st.density); for (let i = 0; i < F.length; i++) F[i] = T[i] < d ? 1 : 0; return F; }
    if (pat === "scanroll") {
        const pos = n > 0 ? (f / n) * (h + scale) : speed * f;
        for (let y = 0; y < h; y++) {
            let r = (y - pos + scale) % (h + scale); if (r < 0) r += (h + scale);   // numpy's float mod
            const dd = r - scale;
            const band = Math.min(Math.max(1 - Math.abs(dd) / Math.max(scale * 0.5, 1), 0), 1);
            for (let x = 0; x < w; x++) F[y * w + x] = -band;
        }
        return F;
    }
    if (pat === "flicker") { const v = (hashU32(f + 7, 11, seed) & 0xFFFFFF) / 16777216; F.fill(v * 2 - 1); return F; }
    if (pat === "breathe") { const ph = n > 0 ? f / n : f * speed / 60; F.fill(Math.sin(2 * Math.PI * ph)); return F; }
    if (pat === "drift") { const T = loopNoise(h, w, scale, speed, f, n, seed); for (let i = 0; i < F.length; i++) F[i] = T[i] * 2 - 1; return F; }
    if (pat === "turbulence") {
        let amp = 1, tot = 0, sc = scale, sp = speed;
        for (let o = 0; o < 3; o++) {
            const T = loopNoise(h, w, sc, sp, f, n, seed + 101 * o);
            for (let i = 0; i < F.length; i++) F[i] += T[i] * amp;
            tot += amp; amp *= 0.5; sc = Math.max(sc * 0.5, 1); sp *= 1.7;
        }
        for (let i = 0; i < F.length; i++) F[i] = (F[i] / tot) * 2 - 1;
        return F;
    }
    throw new Error(pat);
}

/** rgb Float64Array H*W*3 -> Uint8ClampedArray RGBA, one frame of FX Temporal. */
export function temporalRender(rgb, H, W, st, frame) {
    st = Object.assign({}, T_DEFAULTS, st || {});
    const F = temporalField(st, H, W, frame | 0), a = Number(st.amount), mul = st.mode === "multiply";
    const out = new Uint8ClampedArray(H * W * 4);
    for (let i = 0; i < H * W; i++) {
        const g = a * F[i];
        for (let c = 0; c < 3; c++) {
            const v = mul ? rgb[i * 3 + c] * (1 + g) : rgb[i * 3 + c] + g;
            out[i * 4 + c] = Math.floor(Math.min(Math.max(v, 0), 1) * 255 + 0.5);
        }
        out[i * 4 + 3] = 255;
    }
    return out;
}

// ============================================================================= E3 (v1232): the look
// FX Look -- mirror of look_render in nodes/ph_fx_core.py. Blurs run on prefix sums in the same
// sequential order as numpy's cumsum, so the sums agree bit for bit.

export const L_DEFAULTS = {
    gradient_amount: 0.0, colour_a: "#1A0E2A", colour_b: "#F7E7C6",
    glow_threshold: 0.6, glow_radius: 12.0, glow_amount: 0.0, halation: 0.0,
    aberration: 0.0, aberration_mode: "radial", aberration_angle: 0.0,
    bleed: 0.0, tracking: 0.0,
    scanlines: 0.0, scanline_period: 3.0, mask: 0.0,
    grain: 0.0, grain_size: 1.0, vignette: 0.0,
    loop_frames: 0, pattern_seed: 0,
};
export const L_FIELDS = Object.keys(L_DEFAULTS);
export const ABERRATION_MODES = ["radial", "linear"];
export const L_NUMERIC = ["gradient_amount", "glow_threshold", "glow_radius", "glow_amount", "halation", "aberration",
    "aberration_angle", "bleed", "tracking", "scanlines", "scanline_period", "mask", "grain", "grain_size", "vignette"];
for (const p of L_NUMERIC) if (!TRACK_PARAMS.includes(p)) TRACK_PARAMS.push(p);

const rnd = (v) => Math.floor(v + 0.5);

/** Box blur of radius r along rows (axis 1) or columns (axis 0) of a (h,w,C) Float64Array, replicated
 *  edges, prefix sums -- numpy's cumsum order. */
export function boxBlur1d(x, h, w, C, r, axis) {
    r = r | 0;
    if (r <= 0) return x;
    const out = new Float64Array(h * w * C);
    const n = axis === 1 ? w : h, m = axis === 1 ? h : w, inv = 1 / (2 * r + 1);
    const step = axis === 1 ? C : w * C;                 // stride along the blurred axis
    const s = new Float64Array(n + 2 * r + 1);
    for (let line = 0; line < m; line++) for (let c = 0; c < C; c++) {
        const base = axis === 1 ? line * w * C + c : line * C + c;
        s[0] = 0;
        for (let i = 0; i < n + 2 * r; i++) { const src = i < r ? 0 : i >= n + r ? n - 1 : i - r; s[i + 1] = s[i] + x[base + src * step]; }
        for (let i = 0; i < n; i++) out[base + i * step] = (s[i + 2 * r + 1] - s[i]) * inv;
    }
    return out;
}

export function blur(x, h, w, C, radius) {
    const r = rnd(radius * 0.5);
    if (r <= 0) return x;
    for (let k = 0; k < 3; k++) { x = boxBlur1d(x, h, w, C, r, 0); x = boxBlur1d(x, h, w, C, r, 1); }
    return x;
}

function sample(x, h, w, C, c, yy, xx) {
    const x0f = Math.floor(xx), y0f = Math.floor(yy), fx = xx - x0f, fy = yy - y0f;
    const x1 = Math.min(Math.max(x0f + 1, 0), w - 1), y1 = Math.min(Math.max(y0f + 1, 0), h - 1);
    const x0 = Math.min(Math.max(x0f, 0), w - 1), y0 = Math.min(Math.max(y0f, 0), h - 1);
    const a = x[(y0 * w + x0) * C + c], b = x[(y0 * w + x1) * C + c], cc = x[(y1 * w + x0) * C + c], d = x[(y1 * w + x1) * C + c];
    const top = a + (b - a) * fx;
    return top + ((cc + (d - cc) * fx) - top) * fy;
}

/** rgb Float64Array H*W*3 -> Uint8ClampedArray RGBA, one frame of FX Look. */
export function lookRender(rgb, H, W, st, frame) {
    st = Object.assign({}, L_DEFAULTS, st || {});
    let x = Float64Array.from(rgb);
    const n = st.loop_frames | 0, f = n > 0 ? (((frame | 0) % n) + n) % n : (frame | 0), seed = st.pattern_seed | 0;
    const N = H * W;
    // 1 gradient map
    const ga = Number(st.gradient_amount);
    if (ga > 0) {
        const pa = parseHex(st.colour_a), pb = parseHex(st.colour_b);
        const a = (pa[0] || parseHex(L_DEFAULTS.colour_a)[0]).map((v) => v / 255), b = (pb[0] || parseHex(L_DEFAULTS.colour_b)[0]).map((v) => v / 255);
        for (let i = 0; i < N; i++) { const L = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); for (let c = 0; c < 3; c++) { const g = a[c] + (b[c] - a[c]) * L; x[i * 3 + c] = x[i * 3 + c] + (g - x[i * 3 + c]) * ga; } }
    }
    // 2 glow / halation
    const gl = Number(st.glow_amount);
    if (gl > 0) {
        const thr = Number(st.glow_threshold), src = new Float64Array(N * 3), den = Math.max(1 - thr, 1e-6);
        for (let i = 0; i < N; i++) { const br = clamp01((luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]) - thr) / den); for (let c = 0; c < 3; c++) src[i * 3 + c] = x[i * 3 + c] * br; }
        const bl = blur(src, H, W, 3, Number(st.glow_radius)), hal = Number(st.halation), tint = [1, 1 - 0.55 * hal, 1 - 0.8 * hal];
        for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = clamp01(x[i * 3 + c] + bl[i * 3 + c] * tint[c] * gl);
    }
    // 3 chromatic aberration
    const ab = Number(st.aberration);
    if (ab > 0) {
        const out = Float64Array.from(x), lin = st.aberration_mode === "linear";
        const ang = Number(st.aberration_angle) * Math.PI / 180, cx = (W - 1) / 2, cy = (H - 1) / 2, rr = Math.max(Math.sqrt(cx * cx + cy * cy), 1);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const dx = lin ? Math.cos(ang) * ab : (xx - cx) / rr * ab, dy = lin ? Math.sin(ang) * ab : (y - cy) / rr * ab;
            out[(y * W + xx) * 3] = sample(x, H, W, 3, 0, y - dy, xx - dx);
            out[(y * W + xx) * 3 + 2] = sample(x, H, W, 3, 2, y + dy, xx + dx);
        }
        x = out;
    }
    // 4 VHS
    const bd = Number(st.bleed);
    if (bd > 0) {
        const L = new Float64Array(N), ch = new Float64Array(N * 3);
        for (let i = 0; i < N; i++) { L[i] = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); for (let c = 0; c < 3; c++) ch[i * 3 + c] = x[i * 3 + c] - L[i]; }
        const bl = boxBlur1d(ch, H, W, 3, rnd(bd * 24), 1);
        for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = clamp01(L[i] + bl[i * 3 + c]);
    }
    const tk = Number(st.tracking);
    if (tk > 0) {
        const band = Math.max(H * 0.06, 4), pos0 = n > 0 ? f / n : f * 0.03, pos = pos0 - Math.floor(pos0);
        const centre = pos * (H + 2 * band) - band, out = new Float64Array(N * 3), wrow = new Float64Array(H);
        for (let y = 0; y < H; y++) {
            wrow[y] = clamp01(1 - Math.abs(y - centre) / band);
            const jit = (hashU32(y, f + 1, seed) & 0xFFFF) / 65536;
            const sh = Math.floor((jit * 2 - 1) * tk * 24 * wrow[y] + 0.5);
            for (let xx = 0; xx < W; xx++) { const sx = (((xx - sh) % W) + W) % W; for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(y * W + sx) * 3 + c]; }
        }
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const nz = (hashU32(xx, y, seed + 7 + f) & 0xFFFF) / 65536, wv = wrow[y];
            for (let c = 0; c < 3; c++) x[(y * W + xx) * 3 + c] = clamp01(out[(y * W + xx) * 3 + c] + (nz - 0.5) * tk * 0.6 * wv + wv * tk * 0.15);
        }
    }
    // 5 CRT
    const sc = Number(st.scanlines);
    if (sc > 0) {
        const per = Math.max(Number(st.scanline_period), 1), lift = 1 + sc * 0.25;
        for (let y = 0; y < H; y++) { const line = 0.5 + 0.5 * Math.cos(2 * Math.PI * y / per), g = 1 - sc * 0.6 * line; for (let xx = 0; xx < W; xx++) for (let c = 0; c < 3; c++) { const i = (y * W + xx) * 3 + c; x[i] = clamp01(x[i] * g * lift); } }
    }
    const mk = Number(st.mask);
    if (mk > 0) {
        const lift = 1 + mk * 0.2;
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) { const col = xx % 3; for (let c = 0; c < 3; c++) { const i = (y * W + xx) * 3 + c; x[i] = clamp01(x[i] * (col === c ? 1 : 1 - mk * 0.5) * lift); } }
    }
    // 6 grain
    const gr = Number(st.grain);
    if (gr > 0) {
        const s = Math.max(rnd(Number(st.grain_size)), 1), hh = Math.ceil(H / s), ww = Math.ceil(W / s);
        const nz = noiseMap("white noise", hh, ww, seed + 101 + f, [0, 0]);
        for (let y = 0; y < H; y++) { const cy = Math.min(Math.floor(y / s), hh - 1); for (let xx = 0; xx < W; xx++) { const v = (nz[cy * ww + Math.min(Math.floor(xx / s), ww - 1)] - 0.5) * gr * 0.5; for (let c = 0; c < 3; c++) { const i = (y * W + xx) * 3 + c; x[i] = clamp01(x[i] + v); } } }
    }
    // 7 vignette
    const vg = Number(st.vignette);
    if (vg > 0) {
        const cx = (W - 1) / 2, cy = (H - 1) / 2, rr = Math.max(Math.sqrt(cx * cx + cy * cy), 1);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const d = Math.sqrt((xx - cx) * (xx - cx) + (y - cy) * (y - cy)) / rr;
            const fall = 1 - vg * clamp01(d - 0.35) / 0.65;
            for (let c = 0; c < 3; c++) { const i = (y * W + xx) * 3 + c; x[i] = clamp01(x[i] * fall); }
        }
    }
    const out = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.floor(clamp01(x[i * 3 + c]) * 255 + 0.5); out[i * 4 + 3] = 255; }
    return out;
}

export const DCT_C = [
    [0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738, 0.3535533905932738],
    [0.4903926402016152, 0.4157348061512726, 0.27778511650980114, 0.09754516100806417, -0.0975451610080641, -0.277785116509801, -0.4157348061512727, -0.4903926402016152],
    [0.46193976625564337, 0.19134171618254492, -0.19134171618254486, -0.46193976625564337, -0.4619397662556434, -0.19134171618254517, 0.191341716182545, 0.46193976625564326],
    [0.4157348061512726, -0.0975451610080641, -0.4903926402016152, -0.2777851165098011, 0.2777851165098009, 0.4903926402016152, 0.09754516100806439, -0.41573480615127256],
    [0.3535533905932738, -0.35355339059327373, -0.35355339059327384, 0.3535533905932737, 0.35355339059327384, -0.35355339059327334, -0.35355339059327356, 0.3535533905932733],
    [0.27778511650980114, -0.4903926402016152, 0.09754516100806415, 0.41573480615127273, -0.41573480615127256, -0.09754516100806401, 0.4903926402016153, -0.27778511650980076],
    [0.19134171618254492, -0.4619397662556434, 0.46193976625564326, -0.19134171618254495, -0.19134171618254528, 0.46193976625564337, -0.4619397662556432, 0.19134171618254478],
    [0.09754516100806417, -0.2777851165098011, 0.41573480615127273, -0.4903926402016153, 0.4903926402016152, -0.4157348061512725, 0.27778511650980076, -0.09754516100806429],
];

// ============================================================================= E4 (v1233): the glitch
// FX Glitch -- mirror of glitch_render in nodes/ph_fx_core.py. Trig goes through psin (a polynomial),
// the DCT uses DCT_C and sums its eight terms in the same order; sorts are stable in both runtimes.

export const G_DEFAULTS = {
    warp_amount: 0.0, warp_mode: "wave", warp_scale: 64.0,
    jpeg_amount: 0.0, jpeg_quality: 20.0,
    block_amount: 0.0, block_size: 16,
    sort_amount: 0.0, sort_threshold: 0.5, sort_direction: "horizontal",
    wave_amount: 0.0, wave_period: 48.0,
    slice_amount: 0.0, slice_height: 12,
    band_amount: 0.0,
    ascii_amount: 0.0, ascii_cell: 8,
    loop_frames: 0, pattern_seed: 0,
};
export const G_FIELDS = Object.keys(G_DEFAULTS);
export const WARP_MODES = ["wave", "ripple", "twirl"];
export const SORT_DIRECTIONS = ["horizontal", "vertical"];
export const G_NUMERIC = ["warp_amount", "warp_scale", "jpeg_amount", "jpeg_quality", "block_amount", "block_size", "sort_amount",
    "sort_threshold", "wave_amount", "wave_period", "slice_amount", "slice_height", "band_amount", "ascii_amount", "ascii_cell"];
for (const p of G_NUMERIC) if (!TRACK_PARAMS.includes(p)) TRACK_PARAMS.push(p);
for (const p of ["block_size", "slice_height", "ascii_cell"]) INT_PARAMS.add(p);

const TWO_PI = 6.283185307179586, PI = 3.141592653589793;
export const JPEG_Q = [
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]];
export const ASCII_RAMP = [
    ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    ["00000", "00000", "00000", "00000", "00000", "00100", "00000"],
    ["00000", "00100", "00000", "00000", "00000", "00100", "00000"],
    ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    ["00000", "10101", "01110", "11111", "01110", "10101", "00000"],
    ["01010", "01010", "11111", "01010", "11111", "01010", "01010"],
    ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    ["01110", "10001", "10111", "10101", "10111", "10000", "01110"],
];

export function psin(x) {
    const r = x - TWO_PI * Math.floor((x + PI) / TWO_PI), r2 = r * r;
    return r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0 + r2 * (1.0 / 6227020800.0 + r2 * (-1.0 / 1307674368000.0))))))));
}
const pcos = (x) => psin(x + PI / 2.0);
const h01 = (x, y, seed) => (hashU32(x, y, seed) & 0xFFFF) / 65536;

function dct8(X) {           // X: Float64Array(64) row-major -> F
    const T = new Float64Array(64), F = new Float64Array(64);
    for (let i = 0; i < 8; i++) for (let u = 0; u < 8; u++) for (let j = 0; j < 8; j++) T[u * 8 + j] = T[u * 8 + j] + DCT_C[u][i] * X[i * 8 + j];
    for (let j = 0; j < 8; j++) for (let u = 0; u < 8; u++) for (let v = 0; v < 8; v++) F[u * 8 + v] = F[u * 8 + v] + T[u * 8 + j] * DCT_C[v][j];
    return F;
}
function idct8(F) {
    const T = new Float64Array(64), X = new Float64Array(64);
    for (let u = 0; u < 8; u++) for (let i = 0; i < 8; i++) for (let v = 0; v < 8; v++) T[i * 8 + v] = T[i * 8 + v] + DCT_C[u][i] * F[u * 8 + v];
    for (let v = 0; v < 8; v++) for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) X[i * 8 + j] = X[i * 8 + j] + T[i * 8 + v] * DCT_C[v][j];
    return X;
}

function jpegLuma(Y, H, W, quality, amount, seed, f) {
    const hb = Math.ceil(H / 8), wb = Math.ceil(W / 8), q = Number(quality);
    const scale = q < 50 ? 5000 / q : 200 - 2 * q;
    const Q = new Float64Array(64);
    for (let u = 0; u < 8; u++) for (let v = 0; v < 8; v++) Q[u * 8 + v] = Math.min(Math.max(Math.floor((JPEG_Q[u][v] * scale + 50) / 100), 1), 255);
    const out = new Float64Array(H * W), blk = new Float64Array(64);
    for (let by = 0; by < hb; by++) for (let bx = 0; bx < wb; bx++) {
        for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { const y = Math.min(by * 8 + i, H - 1), x = Math.min(bx * 8 + j, W - 1); blk[i * 8 + j] = Y[y * W + x] * 255 - 128; }
        const F = dct8(blk), K = new Float64Array(64);
        for (let k = 0; k < 64; k++) K[k] = Math.floor(F[k] / Q[k] + 0.5);
        if (amount > 0) {
            const bi = by * wb + bx;
            if (h01(bi, f + 3, seed) < amount) {
                const pos = hashU32(bi, f + 5, seed + 1) % 64, val = Math.floor(h01(bi, f + 9, seed + 2) * 63) - 31;
                K[pos] = K[pos] + val;
            }
        }
        for (let k = 0; k < 64; k++) K[k] = K[k] * Q[k];
        const X = idct8(K);
        for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { const y = by * 8 + i, x = bx * 8 + j; if (y < H && x < W) out[y * W + x] = clamp01((X[i * 8 + j] + 128) / 255); }
    }
    return out;
}

function sortLines(x, H, W, thr, horizontal, seed, f, amount) {
    const out = Float64Array.from(x), nLines = horizontal ? H : W, len = horizontal ? W : H;
    const L = new Float64Array(H * W);
    for (let i = 0; i < H * W; i++) L[i] = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
    const idx = (li, k) => horizontal ? li * W + k : k * W + li;
    for (let li = 0; li < nLines; li++) {
        if (!(h01(li, f + 11, seed + 3) < amount)) continue;
        let k = 0;
        while (k < len) {
            if (!(L[idx(li, k)] >= thr)) { k++; continue; }
            let e = k;
            while (e < len && L[idx(li, e)] >= thr) e++;
            if (e - k >= 2) {
                const order = Array.from({ length: e - k }, (_, i) => k + i).sort((a, b) => L[idx(li, a)] - L[idx(li, b)]);   // stable
                for (let i = 0; i < order.length; i++) for (let c = 0; c < 3; c++) out[idx(li, k + i) * 3 + c] = x[idx(li, order[i]) * 3 + c];
            }
            k = e;
        }
    }
    return out;
}

function sampleRGB(x, H, W, Y, X, out, o) {
    for (let c = 0; c < 3; c++) {
        const x0f = Math.floor(X), y0f = Math.floor(Y), fx = X - x0f, fy = Y - y0f;
        const x1 = Math.min(Math.max(x0f + 1, 0), W - 1), y1 = Math.min(Math.max(y0f + 1, 0), H - 1);
        const x0 = Math.min(Math.max(x0f, 0), W - 1), y0 = Math.min(Math.max(y0f, 0), H - 1);
        const a = x[(y0 * W + x0) * 3 + c], b = x[(y0 * W + x1) * 3 + c], cc = x[(y1 * W + x0) * 3 + c], d = x[(y1 * W + x1) * 3 + c];
        const top = a + (b - a) * fx;
        out[o + c] = top + ((cc + (d - cc) * fx) - top) * fy;
    }
}

/** rgb Float64Array H*W*3 -> Uint8ClampedArray RGBA, one frame of FX Glitch. */
export function glitchRender(rgb, H, W, st, frame) {
    st = Object.assign({}, G_DEFAULTS, st || {});
    let x = Float64Array.from(rgb);
    const N = H * W, n = st.loop_frames | 0, f = n > 0 ? (((frame | 0) % n) + n) % n : (frame | 0);
    const ph = n > 0 ? f / n : f * 0.02, seed = st.pattern_seed | 0;
    // 1 warp
    const wa = Number(st.warp_amount);
    if (wa > 0) {
        const sc = Math.max(Number(st.warp_scale), 4), amp = wa * sc * 0.5, mode = st.warp_mode, out = new Float64Array(N * 3);
        const cx = (W - 1) / 2, cy = (H - 1) / 2, rr = Math.max(Math.sqrt(cx * cx + cy * cy), 1);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            let X, Y;
            if (mode === "wave") { X = xx + amp * psin(TWO_PI * (y / sc + ph)); Y = y; }
            else if (mode === "ripple") { const d = Math.sqrt((xx - cx) * (xx - cx) + (y - cy) * (y - cy)); const r = amp * psin(TWO_PI * (d / sc - ph)); const dd = Math.max(d, 1e-6); X = xx + (xx - cx) / dd * r; Y = y + (y - cy) / dd * r; }
            else { const d = Math.sqrt((xx - cx) * (xx - cx) + (y - cy) * (y - cy)) / rr; const ang = wa * 2 * clamp01(1 - d) * psin(TWO_PI * ph + PI / 2); const ca = pcos(ang), sa = psin(ang); X = cx + (xx - cx) * ca - (y - cy) * sa; Y = cy + (xx - cx) * sa + (y - cy) * ca; }
            sampleRGB(x, H, W, Y, X, out, (y * W + xx) * 3);
        }
        x = out;
    }
    // 2 jpeg
    const ja = Number(st.jpeg_amount);
    if (ja > 0) {
        const Y0 = new Float64Array(N), cr = new Float64Array(N), cb = new Float64Array(N);
        for (let i = 0; i < N; i++) { Y0[i] = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); cr[i] = x[i * 3] - Y0[i]; cb[i] = x[i * 3 + 2] - Y0[i]; }
        const h2 = Math.floor(H / 2), w2 = Math.floor(W / 2);
        const sub = (a) => {   // box 2x2 down then nearest up (ragged edge: last cell, as nearest_up / box_down do)
            if (h2 < 1 || w2 < 1) return a;
            const d = new Float64Array(h2 * w2);
            for (let y = 0; y < h2; y++) for (let xx = 0; xx < w2; xx++) d[y * w2 + xx] = (a[(2 * y) * W + 2 * xx] + a[(2 * y) * W + 2 * xx + 1] + a[(2 * y + 1) * W + 2 * xx] + a[(2 * y + 1) * W + 2 * xx + 1]) * 0.25;
            const o = new Float64Array(N);
            for (let y = 0; y < H; y++) { const sy = Math.min(Math.floor(y / 2), h2 - 1); for (let xx = 0; xx < W; xx++) o[y * W + xx] = d[sy * w2 + Math.min(Math.floor(xx / 2), w2 - 1)]; }
            return o;
        };
        const cr2 = sub(cr), cb2 = sub(cb);
        const Y1 = jpegLuma(Y0, H, W, st.jpeg_quality, ja, seed, f);
        for (let i = 0; i < N; i++) { const R = Y1[i] + cr2[i], B = Y1[i] + cb2[i], G = (Y1[i] - 0.2126 * R - 0.0722 * B) / 0.7152; x[i * 3] = clamp01(R); x[i * 3 + 1] = clamp01(G); x[i * 3 + 2] = clamp01(B); }
    }
    // 3 block glitch
    const ba = Number(st.block_amount);
    if (ba > 0) {
        const bs = Math.max(st.block_size | 0, 2), hb = Math.ceil(H / bs), wb = Math.ceil(W / bs), out = Float64Array.from(x);
        for (let iy = 0; iy < hb; iy++) for (let ix = 0; ix < wb; ix++) {
            if (!(h01(ix, iy, seed + 21 + f) < ba)) continue;
            const ox = Math.floor(h01(ix, iy, seed + 22 + f) * 9) - 4, oy = Math.floor(h01(ix, iy, seed + 23 + f) * 5) - 2;
            const sx0 = Math.min(Math.max(ix + ox, 0), wb - 1) * bs, sy0 = Math.min(Math.max(iy + oy, 0), hb - 1) * bs;
            const y0 = iy * bs, x0 = ix * bs, hh = Math.min(y0 + bs, H) - y0, ww = Math.min(x0 + bs, W) - x0;
            const sh = Math.min(hh, H - sy0), sw = Math.min(ww, W - sx0);
            for (let dy = 0; dy < sh; dy++) for (let dx = 0; dx < sw; dx++) for (let c = 0; c < 3; c++) out[((y0 + dy) * W + x0 + dx) * 3 + c] = x[((sy0 + dy) * W + sx0 + dx) * 3 + c];
        }
        x = out;
    }
    // 4 pixel sort
    const sa = Number(st.sort_amount);
    if (sa > 0) x = sortLines(x, H, W, Number(st.sort_threshold), st.sort_direction === "horizontal", seed, f, sa);
    // 5 wave
    const wv = Number(st.wave_amount);
    if (wv > 0) {
        const per = Math.max(Number(st.wave_period), 2), out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) {
            const sh = Math.floor(wv * W * 0.1 * psin(TWO_PI * (y / per + ph)) + 0.5);
            for (let xx = 0; xx < W; xx++) { const sx = (((xx - sh) % W) + W) % W; for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(y * W + sx) * 3 + c]; }
        }
        x = out;
    }
    // 6 slices
    const sl = Number(st.slice_amount);
    if (sl > 0) {
        const shh = Math.max(st.slice_height | 0, 1), nb = Math.ceil(H / shh), out = Float64Array.from(x);
        for (let b = 0; b < nb; b++) {
            if (!(h01(b, f + 31, seed + 4) < sl)) continue;
            const off = Math.floor((h01(b, f + 32, seed + 5) * 2 - 1) * sl * W * 0.25 + 0.5);
            if (off === 0) continue;
            for (let y = b * shh; y < Math.min((b + 1) * shh, H); y++) for (let xx = 0; xx < W; xx++) { const sx = (((xx - off) % W) + W) % W; for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(y * W + sx) * 3 + c]; }
        }
        x = out;
    }
    // 7 bands
    const bd = Number(st.band_amount);
    if (bd > 0) {
        const nb = Math.ceil(H / 16);
        for (let b = 0; b < nb; b++) { if (!(h01(b, f + 41, seed + 6) < bd)) continue; for (let y = b * 16; y < Math.min((b + 1) * 16, H); y++) for (let i = y * W * 3; i < (y + 1) * W * 3; i++) x[i] = 1 - x[i]; }
    }
    // 8 ascii
    const aa = Number(st.ascii_amount);
    if (aa > 0) {
        const cell = Math.max(st.ascii_cell | 0, 4), hc = Math.ceil(H / cell), wc = Math.ceil(W / cell), inner = Math.max(cell - 2, 1);
        const gy = new Int32Array(cell), gx = new Int32Array(cell);
        for (let k = 0; k < cell; k++) { gy[k] = Math.min(Math.max(Math.floor((k - 1) * 7 / inner), 0), 6); gx[k] = Math.min(Math.max(Math.floor((k - 1) * 5 / inner), 0), 4); }
        const out = Float64Array.from(x);
        for (let cy = 0; cy < hc; cy++) for (let cxx = 0; cxx < wc; cxx++) {
            let r = 0, g = 0, b = 0;
            for (let dy = 0; dy < cell; dy++) for (let dx = 0; dx < cell; dx++) { const y = Math.min(cy * cell + dy, H - 1), xx = Math.min(cxx * cell + dx, W - 1); r += x[(y * W + xx) * 3]; g += x[(y * W + xx) * 3 + 1]; b += x[(y * W + xx) * 3 + 2]; }
            const inv = 1 / (cell * cell); r *= inv; g *= inv; b *= inv;
            const gi = Math.min(Math.max(Math.floor(luma(r, g, b) * 9.999), 0), 9), glyph = ASCII_RAMP[gi];
            for (let dy = 0; dy < cell; dy++) { const y = cy * cell + dy; if (y >= H) break; for (let dx = 0; dx < cell; dx++) { const xx = cxx * cell + dx; if (xx >= W) break;
                const edge = dy === 0 || dy === cell - 1 || dx === 0 || dx === cell - 1;
                const bit = edge ? 0 : Number(glyph[gy[dy]][gx[dx]]);
                const o = (y * W + xx) * 3, m = [r * bit, g * bit, b * bit];
                for (let c = 0; c < 3; c++) out[o + c] = x[o + c] + (m[c] - x[o + c]) * aa; } }
        }
        x = out;
    }
    const out = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.floor(clamp01(x[i * 3 + c]) * 255 + 0.5); out[i * 4 + 3] = 255; }
    return out;
}


// ============================================================================= v1235: screen and film
export const S_DEFAULTS = {
    posterize: 0, solarize: 0.0, false_colour: "none", false_amount: 0.0,
    edge_glow: 0.0, edge_radius: 6.0, edge_colour: "#40E0FF", interlace: 0.0, interlace_dim: 0.3,
    vroll: 0.0, vroll_bar: 24, ghost: 0.0, ghost_offset: 12.0, ghost_angle: 0.0, mirror: "none", barrel: 0.0,
    loop_frames: 0, pattern_seed: 0,
};
export const S_FIELDS = Object.keys(S_DEFAULTS);
export const FALSE_COLOURS = ["none", "night green", "thermal iron", "hologram cyan", "amber tube", "x-ray"];
export const MIRRORS = ["none", "left", "right", "top", "bottom", "kaleido"];
export const S_NUMERIC = ["posterize", "solarize", "false_amount", "edge_glow", "edge_radius", "interlace", "interlace_dim",
    "vroll", "vroll_bar", "ghost", "ghost_offset", "ghost_angle", "barrel"];
export const FALSE_RAMPS = {
    "night green": [[0, 8, 0], [0, 70, 10], [60, 200, 60], [210, 255, 200]],
    "thermal iron": [[0, 0, 0], [40, 0, 90], [160, 0, 120], [240, 90, 0], [255, 200, 0], [255, 255, 255]],
    "hologram cyan": [[0, 10, 20], [0, 90, 130], [60, 220, 255], [220, 255, 255]],
    "amber tube": [[10, 4, 0], [120, 50, 0], [255, 170, 0], [255, 240, 180]],
    "x-ray": [[255, 255, 255], [120, 160, 200], [20, 40, 80], [0, 0, 0]],
};
export const F_DEFAULTS = {
    fade: 0.0, flicker: 0.0, weave: 0.0, dust: 0.0, dust_size: 2, scratches: 0.0, leak: 0.0, burn: 0.0,
    loop_frames: 0, pattern_seed: 0,
};
export const F_FIELDS = Object.keys(F_DEFAULTS);
export const F_NUMERIC = ["fade", "flicker", "weave", "dust", "dust_size", "scratches", "leak", "burn"];
export const SCRATCH_LIGHT = 0.2;   // v1585: share of light scratches (node widget outside F_FIELDS)
export const INTERMITTENCY = 0.0;   // v1590: how unevenly the reel is soiled (node widget outside F_FIELDS)
for (const p of S_NUMERIC) if (!TRACK_PARAMS.includes(p)) TRACK_PARAMS.push(p);
for (const p of F_NUMERIC) if (!TRACK_PARAMS.includes(p)) TRACK_PARAMS.push(p);
for (const p of ["posterize", "vroll_bar", "dust_size"]) INT_PARAMS.add(p);

const hs = (x, y, seed) => (hashU32(x, y, seed) & 0xFFFF) / 65536;    // scalar hash -> [0,1), as _hash_u32 & 0xFFFF / 65536
// v1590: smooth value noise over the frame number -- mirrors _vnoise in ph_fx_core.py
function vnoise(t, step, salt, seed) {
    const k = Math.floor(t / step), u = (t - k * step) / step, sm = u * u * (3.0 - 2.0 * u);
    const a0 = hs(k, salt, seed + 31), a1 = hs(k + 1, salt, seed + 31);
    return a0 + (a1 - a0) * sm;
}
// v1590: how soiled the reel is at frame f -- mirrors reel_level in ph_fx_core.py
export function reelLevel(f, iv, seed, kind) {
    if (!(iv > 0)) return 1.0;
    const lv = 0.65 * vnoise(f, 41, 600 + kind, seed) + 0.35 * vnoise(f, 13, 620 + kind, seed);
    return 1.0 - iv + iv * Math.min(Math.max((lv - 0.35) / 0.3, 0.0), 1.0);
}
export const GATE_HAIR = 0.0;   // v1590: hairs in the projector gate (node widget outside F_FIELDS, appended)
// v1689: the hair as the shadow it is (= HAIR_* of ph_fx_core.py, guard test_v1689): thickness and the disc that
// spreads it by the frame's short side, the tip standing off the film, lint at the root, jerks instead of a tremble
export const HAIR_WIDTH = [0.0034, 0.0016], HAIR_BLUR = [0.0020, 0.0018], HAIR_LEAN = [0.6, 0.8], HAIR_STRIP = 1.2732, HAIR_DEEPEST = 0.92;   // v1690: close to the film -- a dark line with a soft edge
export const HAIR_ROOT = [0.10, 0.35], HAIR_TIP = [0.88, 0.6], HAIR_JERK = [0.006, 0.004], HAIR_REST = [3, 6], HAIR_FLUTTER = 0.0003;
export const HAIR_LONG = [0.08, 0.16], HAIR_CURL = [0.05, 0.09], HAIR_SOFT = 3.0, HAIR_PALE = 0.5;   // v1713: longer, with a second bend
// v1691: a film varied by the run's seed -- mirrors vary_at / vary_walk / vary_factors of ph_fx_core.py
export const VARY_SPAN = 8, VARY_HAIR = [0.07, 0.12, 0.12, 0.12];
export const VARY_SPREAD = { flicker: 0.35, weave: 0.3, dust: 0.35, scratches: 0.35, gate_hair: 0.35 };
const VARY_SALT = { flicker: 11, weave: 12, dust: 13, scratches: 14, gate_hair: 15 };
export function varyAt(vs, base, salt) {
    const p = vs + Math.floor(hs(salt, 5, base + 61) * VARY_SPAN), k = Math.floor(p / VARY_SPAN);
    return [k, (p - k * VARY_SPAN) / VARY_SPAN];
}
const post = (k, salt, base) => hs(k % 2147483648, 100 + salt, base + 67 + Math.floor(k / 2147483648));
export function varyWalk(vs, base, salt) {
    const [k, u] = varyAt(vs, base, salt), s = u * u * (3.0 - 2.0 * u);
    return (Math.sqrt(1.0 - s) * (2.0 * post(k, salt, base) - 1.0) + Math.sqrt(s) * (2.0 * post(k + 1, salt, base) - 1.0)) * Math.sqrt(3.0);
}
export function varyFactors(vs, base, amount) {
    const o = {};
    for (const k in VARY_SPREAD) o[k] = Math.exp(amount * VARY_SPREAD[k] * varyWalk(vs, base, VARY_SALT[k]));
    return o;
}
// the variation an FX Film node asks for -> [seed, amount], null when it is off. A wired seed is read from the node it
// comes from (the widget of the output's name, else its seed), so the panes show the seed the next run takes.
/** the number a wire brings to the input `name` (read from the widget of the node it comes from, through reroutes) --
 *  undefined when nothing is wired or nothing can be read */
export function wiredNumber(node, name) {
    const w = (n, q) => (n && n.widgets || []).find((x) => x.name === q);
    let at = node;
    for (let hop = 0; hop < 8; hop++) {
        const i = (at.inputs || []).findIndex((s) => (hop ? s.link != null : s.name === name));
        if (i < 0 || at.inputs[i].link == null) return undefined;
        let from = null, link = null;
        try { from = at.getInputNode(i); link = at.getInputLink ? at.getInputLink(i) : null; } catch (e) { /* none */ }
        if (!from) return undefined;
        const out = link && from.outputs && from.outputs[link.origin_slot];
        const src = w(from, out ? out.name : "seed") || w(from, "seed") || w(from, "noise_seed") || w(from, "value");
        if (src) return Number(src.value);
        at = from;
    }
    return undefined;
}
export const isWired = (node, name) => (node.inputs || []).some((s) => s.name === name && s.link != null);
export function varyOf(node) {
    const w = (n, name) => (n && n.widgets || []).find((q) => q.name === name);
    const on = w(node, "vary_by_seed"), am = w(node, "vary_amount");
    if (!on || !on.value || !(Number(am ? am.value : 1) > 0)) return null;
    const wired = wiredNumber(node, "vary_seed"), v = wired === undefined ? (w(node, "vary_seed") || {}).value : wired;
    return [Math.max(0, Math.floor(Number(v) || 0)), Math.min(2, Number(am ? am.value : 1))];
}
// v1590: hairs in the gate -> mask (H*W) -- mirrors gate_hair_mask in ph_fx_core.py; v1689: the density of the shadow
// v1691, vary [seed, amount]: another hair every VARY_SPAN seeds, in between a little further along its edge
export function gateHairMask(H, W, gh, f, seed, vary, soft = 1.0) {
    const m = new Float64Array(H * W), k = gh > 0 ? 1 : 0, mn = Math.min(H, W);   // v1713: one hair at a time; gh = how readily one is caught
    for (let j = 0; j < k; j++) {
        const L = 48 + Math.floor(hs(j, 701, seed + 41) * 144.0), ph = Math.floor(hs(j, 703, seed + 41) * L);
        const e = Math.floor((f + ph) / L), t = (f + ph) - e * L, key = j * 1009 + e;
        const life = Math.floor(L * (0.45 + 0.5 * hs(key, 1, seed + 43)));
        if (t >= life || hs(key, 2, seed + 43) < 1.0 - gh) continue;
        let sh = seed, vw = [0, 0, 0, 0];
        if (vary) {
            sh = seed + 1 + Math.floor(post(varyAt(vary[0], seed, 5000 + key)[0], 5000 + key, seed) * 65536.0);
            vw = VARY_HAIR.map((a, i) => vary[1] * a * varyWalk(vary[0], seed, 6000 + 4 * key + i));
        }
        const side = Math.floor(hs(key, 3, sh + 43) * 4.0);
        let ln = (HAIR_LONG[0] + HAIR_LONG[1] * hs(key, 4, sh + 43)) * mn, al = 0.1 + 0.8 * hs(key, 5, sh + 43);
        if (vary) { ln = ln * Math.exp(vw[3]); al = Math.min(Math.max(al + vw[0], 0.04), 0.96); }
        let ax, ay, dx, dy;
        if (side === 0) { ax = al * W; ay = -2.0; dx = 0.0; dy = 1.0; }
        else if (side === 1) { ax = al * W; ay = H + 1.0; dx = 0.0; dy = -1.0; }
        else if (side === 2) { ax = -2.0; ay = al * H; dx = 1.0; dy = 0.0; }
        else { ax = W + 1.0; ay = al * H; dx = -1.0; dy = 0.0; }
        const tx = -dy, ty = dx;
        const rest = HAIR_REST[0] + Math.floor(hs(key, 12, seed + 43) * HAIR_REST[1]), s = key * 131 + Math.floor(t / rest);
        const bend = (hs(key, 6, sh + 43) * 2.0 - 1.0) * 0.9 + vw[1] + ((hs(s, 9001 + j, seed + 45) * 2.0 - 1.0) * HAIR_JERK[0] + (hs(f, 9201 + j, seed + 45) * 2.0 - 1.0) * HAIR_FLUTTER) * mn / ln;
        const tilt = (hs(key, 7, sh + 43) * 2.0 - 1.0) * 0.6 + vw[2] + ((hs(s, 9101 + j, seed + 45) * 2.0 - 1.0) * HAIR_JERK[1] + (hs(f, 9301 + j, seed + 45) * 2.0 - 1.0) * HAIR_FLUTTER) * mn / ln;
        const reach = ln * (0.6 + 0.4 * hs(key, 8, sh + 43));
        const ex = ax + dx * reach + tx * ln * tilt, ey = ay + dy * reach + ty * ln * tilt;
        const cx = ax + dx * ln * 0.5 + tx * ln * bend, cy = ay + dy * ln * 0.5 + ty * ln * bend;
        const w0 = (HAIR_WIDTH[0] + HAIR_WIDTH[1] * hs(key, 9, sh + 43)) * mn, b0 = (HAIR_BLUR[0] + HAIR_BLUR[1] * hs(key, 10, sh + 43)) * mn * soft;
        const lean = HAIR_LEAN[0] + HAIR_LEAN[1] * hs(key, 11, sh + 43), n = Math.max(8, Math.trunc(ln * 1.3));
        const curl = (HAIR_CURL[0] + HAIR_CURL[1] * hs(key, 13, sh + 43)) * (hs(key, 14, sh + 43) < 0.5 ? 1.0 : -1.0) * ln;
        for (let q = 0; q <= n; q++) {
            const u = q / n;
            const c = curl * 10.4 * u * (1.0 - u) * (1.0 - 2.0 * u);
            const px = (1.0 - u) * (1.0 - u) * ax + 2.0 * (1.0 - u) * u * cx + u * u * ex + tx * c;
            const py = (1.0 - u) * (1.0 - u) * ay + 2.0 * (1.0 - u) * u * cy + u * u * ey + ty * c;
            let w = w0;
            if (u < HAIR_ROOT[0]) w = w0 * (1.0 + HAIR_ROOT[1] * (1.0 - u / HAIR_ROOT[0]));
            else if (u > HAIR_TIP[0]) w = w0 * (1.0 - HAIR_TIP[1] * (u - HAIR_TIP[0]) / (1.0 - HAIR_TIP[0]));
            const b = b0 * (1.0 + lean * u) + 1.0, p = Math.min(HAIR_DEEPEST, HAIR_STRIP * w / b), hw = 0.5 * (b + w);
            const y0 = Math.max(Math.floor(py - hw), 0), y1 = Math.min(Math.floor(py + hw) + 1, H - 1);
            const x0 = Math.max(Math.floor(px - hw), 0), x1 = Math.min(Math.floor(px + hw) + 1, W - 1);
            for (let yi = y0; yi <= y1; yi++) {
                const gy = yi - py;
                for (let xi = x0; xi <= x1; xi++) {
                    const gx = xi - px, d = Math.sqrt(gx * gx + gy * gy) / hw;
                    const g = Math.max(1.0 - d * d, 0.0), cov = p * g * Math.sqrt(g);   // the edge rises as the power 1.5
                    if (cov > m[yi * W + xi]) m[yi * W + xi] = cov;
                }
            }
        }
    }
    return m;
}

export function screenRender(rgb, H, W, st, frame) {
    st = Object.assign({}, S_DEFAULTS, st || {});
    let x = Float64Array.from(rgb);
    const N = H * W, n = st.loop_frames | 0, f = n > 0 ? (((frame | 0) % n) + n) % n : (frame | 0);
    const ph = n > 0 ? f / n : f * 0.02;
    // 1 posterize
    const pl = st.posterize | 0;
    if (pl >= 2) { const d = pl - 1; for (let i = 0; i < N * 3; i++) { let v = Math.floor(x[i] * d + 0.5); v = v < 0 ? 0 : v > d ? d : v; x[i] = v / d; } }
    // 2 solarize
    const so = Number(st.solarize);
    if (so > 0) for (let i = 0; i < N * 3; i++) { const v = x[i], w = v > 0.5 ? 1 - v : v; x[i] = v + (w * 2 - v) * so; }
    // 3 false colour
    const fa = Number(st.false_amount);
    if (fa > 0 && FALSE_RAMPS[st.false_colour]) {
        const stops = FALSE_RAMPS[st.false_colour], m = stops.length;
        for (let i = 0; i < N; i++) {
            const L = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
            const pos = clamp01(L) * (m - 1);
            let i0 = Math.floor(pos); i0 = i0 < 0 ? 0 : i0 > m - 2 ? m - 2 : i0;
            const t = pos - i0;
            for (let c = 0; c < 3; c++) { const a = stops[i0][c] / 255, b = stops[i0 + 1][c] / 255; x[i * 3 + c] = x[i * 3 + c] + ((a + (b - a) * t) - x[i * 3 + c]) * fa; }
        }
    }
    // 4 edge glow
    const eg = Number(st.edge_glow);
    if (eg > 0) {
        let col = parseHex(st.edge_colour); col = (col.length ? col[0] : parseHex(S_DEFAULTS.edge_colour)[0]).map((v) => v / 255);
        const L = new Float64Array(N);
        for (let i = 0; i < N; i++) L[i] = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
        let e = new Float64Array(N);
        const at = (y, xx) => L[(y < 0 ? 0 : y >= H ? H - 1 : y) * W + (xx < 0 ? 0 : xx >= W ? W - 1 : xx)];
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const gx = ((at(y - 1, xx + 1) + 2.0 * at(y, xx + 1) + at(y + 1, xx + 1)) - (at(y - 1, xx - 1) + 2.0 * at(y, xx - 1) + at(y + 1, xx - 1)));
            const gy = ((at(y + 1, xx - 1) + 2.0 * at(y + 1, xx) + at(y + 1, xx + 1)) - (at(y - 1, xx - 1) + 2.0 * at(y - 1, xx) + at(y - 1, xx + 1)));
            e[y * W + xx] = clamp01(Math.sqrt(gx * gx + gy * gy) / 8.0 * 2.0);
        }
        if (Number(st.edge_radius) > 0) e = blur(e, H, W, 1, Number(st.edge_radius));
        for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = clamp01(x[i * 3 + c] + e[i] * col[c] * eg);
    }
    // 5 interlace
    const il = Number(st.interlace);
    if (il > 0) {
        const sh = rnd(il), dim = 1 - Number(st.interlace_dim), out = Float64Array.from(x);
        for (let y = 1; y < H; y += 2) for (let xx = 0; xx < W; xx++) { const src = (((xx - sh) % W) + W) % W; for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(y * W + src) * 3 + c] * dim; }
        for (let i = 0; i < N * 3; i++) x[i] = clamp01(out[i]);
    }
    // 6 vertical roll
    const vr = Number(st.vroll);
    if (vr > 0) {
        const off = (((Math.floor(ph * H + 0.5)) % H) + H) % H, bar = st.vroll_bar | 0, seam = (H - off) % H, out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) {
            const sy = (y + off) % H;
            let dim = 1.0;
            if (bar > 0) { const d = (((y - seam) % H) + H) % H; if (d < bar) dim = 1.0 - vr * (1.0 - d / bar); }
            for (let i = 0; i < W * 3; i++) out[y * W * 3 + i] = clamp01(x[sy * W * 3 + i] * dim);
        }
        x = out;
    }
    // 7 ghost
    const gh = Number(st.ghost);
    if (gh > 0) {
        const ang = Number(st.ghost_angle) * (PI / 180.0) + TWO_PI * ph;
        const dx = Number(st.ghost_offset) * pcos(ang), dy = Number(st.ghost_offset) * psin(ang), g = new Float64Array(3);
        const out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            sampleRGB(x, H, W, y - dy, xx - dx, g, 0);
            const o = (y * W + xx) * 3;
            for (let c = 0; c < 3; c++) out[o + c] = gh < 1 ? clamp01(x[o + c] + g[c] * gh) : clamp01(Math.max(x[o + c], g[c]));
        }
        x = out;
    }
    // 8 mirror
    const mm = st.mirror;
    if (mm !== "none") {
        const xi = new Int32Array(W), yi = new Int32Array(H);
        for (let i = 0; i < W; i++) { xi[i] = i; if (mm === "left" || mm === "kaleido") xi[i] = i * 2 < W ? i : W - 1 - i; else if (mm === "right") xi[i] = i * 2 >= W ? i : W - 1 - i; }
        for (let i = 0; i < H; i++) { yi[i] = i; if (mm === "top" || mm === "kaleido") yi[i] = i * 2 < H ? i : H - 1 - i; else if (mm === "bottom") yi[i] = i * 2 >= H ? i : H - 1 - i; }
        const out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(yi[y] * W + xi[xx]) * 3 + c];
        x = out;
    }
    // 9 barrel
    const br = Number(st.barrel);
    if (Math.abs(br) > 1e-9) {
        const cx = (W - 1) / 2, cy = (H - 1) / 2, rr = Math.max(Math.sqrt(cx * cx + cy * cy), 1), out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const u = (xx - cx) / rr, v = (y - cy) / rr, r2 = u * u + v * v, k = 1.0 + br * 0.5 * r2;
            sampleRGB(x, H, W, cy + v * k * rr, cx + u * k * rr, out, (y * W + xx) * 3);
        }
        x = out;
    }
    const out = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.floor(clamp01(x[i * 3 + c]) * 255 + 0.5); out[i * 4 + 3] = 255; }
    return out;
}

/** rgb Float64Array H*W*3 -> Uint8ClampedArray RGBA, one frame of FX Film. */
export function filmRender(rgb, H, W, st, frame) {
    st = Object.assign({}, F_DEFAULTS, st || {});
    let x = Float64Array.from(rgb);
    const N = H * W, n = st.loop_frames | 0, f = n > 0 ? (((frame | 0) % n) + n) % n : (frame | 0), seed = st.pattern_seed | 0;
    const iv = st.intermittency == null ? INTERMITTENCY : Number(st.intermittency);
    // 1 fade
    const fd = Number(st.fade);
    if (fd > 0) for (let i = 0; i < N; i++) {
        const L = luma(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]), sep = [L * 0.95 + 0.08, L * 0.85 + 0.05, L * 0.65 + 0.02];
        for (let c = 0; c < 3; c++) { let v = x[i * 3 + c] * (1.0 - fd * 0.35) + fd * 0.12; v = v + (sep[c] - v) * fd * 0.5; x[i * 3 + c] = v; }
    }
    // 2 flicker
    const fl = Number(st.flicker);
    if (fl > 0) { const v = hs(f + 3, 17, seed), m = 1.0 + (v - 0.5) * fl * 0.6; for (let i = 0; i < N * 3; i++) x[i] = x[i] * m; }   // v1590: always
    // 3 gate weave
    const wv = Number(st.weave);   // v1590: always
    let jx = 0;
    if (wv > 0) {
        // v1653: by the frame's size, more along the film than across -- mirrors WEAVE_ALONG / WEAVE_ACROSS in ph_fx_core.py
        jx = Math.floor((hs(f + 5, 19, seed) * 2.0 - 1.0) * wv * (W * (4.0 / 1080.0)) + 0.5); const jy = Math.floor((hs(f + 7, 23, seed) * 2.0 - 1.0) * wv * (H * (8.0 / 1080.0)) + 0.5);
        const out = new Float64Array(N * 3);
        for (let y = 0; y < H; y++) { const sy = Math.min(Math.max(y - jy, 0), H - 1); for (let xx = 0; xx < W; xx++) { const sx = Math.min(Math.max(xx - jx, 0), W - 1); for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = x[(sy * W + sx) * 3 + c]; } }
        x = out;
    }
    // 4 dust
    const du = Number(st.dust) * reelLevel(f, iv, seed, 2);   // v1590: one frame each; how many follows the reel
    if (du > 0) {
        const k = Math.floor(du * 60.0 + 0.5), s_ = Math.max(st.dust_size | 0, 1);
        for (let i = 0; i < k; i++) {
            const px = Math.floor(hs(i, f + 31, seed + 1) * W), py = Math.floor(hs(i, f + 37, seed + 2) * H), sz = 1 + Math.floor(hs(i, f + 41, seed + 3) * s_);
            const val = hs(i, f + 43, seed + 4) < 0.25 ? 0.9 : 0.05;
            for (let y = py; y < Math.min(py + sz, H); y++) for (let xx = px; xx < Math.min(px + sz, W); xx++) for (let c = 0; c < 3; c++) x[(y * W + xx) * 3 + c] = val;
        }
    }
    // 5 scratches (v1590 tramlines: whole height, 1..5 s, part-way only in the first / last frame) -- mirrors film_render step 5
    const sc = Number(st.scratches);
    if (sc > 0) {
        const k = Math.floor(sc * 6.0 + 0.5), lf = st.scratch_light == null ? SCRATCH_LIGHT : Number(st.scratch_light);
        for (let i = 0; i < k; i++) {
            const L = 24 + Math.floor(hs(i, 211, seed + 5) * 96.0), ph = Math.floor(hs(i, 223, seed + 5) * L);
            const e = Math.floor((f + ph) / L), t = (f + ph) - e * L, key = i * 977 + e;
            if (iv > 0 && hs(key, 9, seed + 11) < iv * 0.7) continue;
            const life = Math.max(1, Math.floor(L * (0.55 + 0.45 * hs(key, 10, seed + 11))));
            if (t >= life) continue;
            const base = hs(key, 1, seed + 11) * W, drift = (hs(key, 2, seed + 11) * 2.0 - 1.0) * 0.35;
            const kk = Math.floor(t / 8), u = (t - kk * 8) / 8.0, sm = u * u * (3.0 - 2.0 * u);
            const w0 = (hs(key, 300 + kk, seed + 12) * 2.0 - 1.0) * 1.5, w1 = (hs(key, 301 + kk, seed + 12) * 2.0 - 1.0) * 1.5;
            const jj = hs(f, 8000 + key, seed + 15) < 0.12 ? (hs(f, 8100 + key, seed + 15) * 2.0 - 1.0) * 2.5 : 0.0;
            let cx = base + drift * t + w0 + (w1 - w0) * sm + jx + jj;   // v1591: now and then a 1..3 px jump
            cx = cx % W; if (cx < 0) cx = cx + W;
            const width = 1.0 + hs(key, 3, seed + 11) * 2.0, val = hs(key, 4, seed + 11) < lf ? 0.92 : 0.04;
            const strength = (0.55 + hs(key, 5, seed + 11) * 0.4) * (0.35 + 0.65 * vnoise(f, 3, 7000 + key, seed));   // v1591: flicker
            let y0 = 0, y1 = H;
            if (t === 0) y0 = Math.floor(hs(key, 8, seed + 11) * H);
            if (t === life - 1) y1 = Math.max(1, Math.floor(hs(key, 7, seed + 11) * H));
            if (y1 <= y0) continue;
            const half = width / 2.0, xa = Math.floor(cx - half - 0.5), xb = Math.floor(cx + half + 0.5);
            for (let y = y0; y < y1; y++) {
                const fy = y + f * H, ki = Math.floor(fy / 48), uy = (fy - ki * 48) / 48.0, sy = uy * uy * (3.0 - 2.0 * uy);
                const a0 = h01(key, ki + 500, seed + 13), a1 = h01(key, ki + 501, seed + 13);
                const o = h01(key, Math.floor(fy / 10) + 900, seed + 14) < 0.42 ? 0.0 : 0.45 + 0.55 * (a0 + (a1 - a0) * sy);   // v1591: dashed
                for (let xi = xa; xi <= xb; xi++) {
                    const cov = Math.min(Math.max(half + 0.5 - Math.abs(xi - cx), 0.0), 1.0);
                    if (!(cov > 0)) continue;
                    const col = ((xi % W) + W) % W, a = (strength * cov) * o;
                    for (let c = 0; c < 3; c++) { const q = (y * W + col) * 3 + c; x[q] = x[q] * (1.0 - a) + val * a; }
                }
            }
        }
        // v1591 flash streaks -- mirrors film_render in ph_fx_core.py
        const kf = Math.floor(sc * 10.0 + 0.5), dens = 0.5 * reelLevel(f, iv, seed, 5);
        for (let i2 = 0; i2 < kf; i2++) {
            const ph2 = Math.floor(hs(i2, 241, seed + 6) * 8.0), e2 = Math.floor((f + ph2) / 8), t2 = (f + ph2) - e2 * 8;
            const key2 = 50000 + i2 * 131 + e2;
            if (hs(key2, 3, seed + 16) >= dens) continue;
            const rl = 1 + Math.floor(hs(key2, 1, seed + 16) * 6.0), so = Math.floor(hs(key2, 2, seed + 16) * (8 - rl + 1));
            if (t2 < so || t2 >= so + rl) continue;
            let cx2 = (hs(key2, 4, seed + 16) * W + jx) % W; if (cx2 < 0) cx2 = cx2 + W;
            const ln2 = (0.25 + 0.75 * hs(key2, 6, seed + 16)) * H, y0 = Math.floor(hs(key2, 5, seed + 16) * (H - ln2)), y1 = Math.min(Math.floor(y0 + ln2), H);
            if (y1 <= y0) continue;
            const half = (0.8 + 0.8 * hs(key2, 7, seed + 16)) / 2.0, val = hs(key2, 8, seed + 16) < lf ? 0.92 : 0.04;
            const strength = (0.35 + 0.45 * hs(key2, 9, seed + 16)) * (0.5 + 0.5 * hs(f, 9000 + i2, seed + 17));
            const xa = Math.floor(cx2 - half - 0.5), xb = Math.floor(cx2 + half + 0.5);
            for (let y = y0; y < y1; y++) {
                const fy = y + f * H, o = h01(key2, Math.floor(fy / 10) + 900, seed + 14) < 0.42 ? 0.0 : 1.0;
                for (let xi = xa; xi <= xb; xi++) {
                    const cov = Math.min(Math.max(half + 0.5 - Math.abs(xi - cx2), 0.0), 1.0);
                    if (!(cov > 0)) continue;
                    const col = ((xi % W) + W) % W, a = (strength * cov) * o;
                    for (let c = 0; c < 3; c++) { const q = (y * W + col) * 3 + c; x[q] = x[q] * (1.0 - a) + val * a; }
                }
            }
        }
    }
    // 6 light leak
    const lk = Number(st.leak);
    if (lk > 0) {
        const nz = loopNoise(H, W, Math.max(H, W) * 0.6, 3.0, f, n, seed + 9), lc = [1.0, 0.45, 0.1];
        for (let i = 0; i < N; i++) { const blob = clamp01((nz[i] - 0.45) * 2.5); for (let c = 0; c < 3; c++) x[i * 3 + c] = x[i * 3 + c] + blob * lc[c] * lk * 0.8; }
    }
    // 7 burn
    const bn = Number(st.burn);
    if (bn > 0) {
        const cx = (W - 1) / 2, cy = (H - 1) / 2, rr = Math.max(Math.sqrt(cx * cx + cy * cy), 1), rc = [0.9, 0.35, 0.05];
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
            const d = Math.sqrt((xx - cx) * (xx - cx) + (y - cy) * (y - cy)) / rr;
            const edge = clamp01((d - 0.55) / 0.45), rim = clamp01(1.0 - Math.abs(d - 0.75) / 0.12), o = (y * W + xx) * 3;
            for (let c = 0; c < 3; c++) x[o + c] = x[o + c] * (1.0 - bn * edge) + rim * rc[c] * bn * 0.6;
        }
    }
    // 8 hair in the gate (v1590): in the projector, after the weave (v1689: its soft shadow, see HAIR_*)
    const gh = st.gate_hair == null ? GATE_HAIR : Number(st.gate_hair);
    if (gh > 0) {
        const hm = gateHairMask(H, W, gh, f, seed, st.vary || null, HAIR_SOFT);
        for (let i = 0; i < N; i++) { const a = HAIR_PALE * hm[i]; if (a > 0) for (let c = 0; c < 3; c++) x[i * 3 + c] = x[i * 3 + c] * (1.0 - a); }   // v1689: a shadow takes light away and adds none
    }
    const out = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.floor(clamp01(x[i * 3 + c]) * 255 + 0.5); out[i * 4 + 3] = 255; }
    return out;
}

// ============================================================================= v1236: the sample clip
export const SAMPLE_W = 320, SAMPLE_H = 240;
export const SAMPLE_STRIP = [[0.9, 0.15, 0.15], [0.95, 0.55, 0.1], [0.95, 0.9, 0.2], [0.2, 0.8, 0.3], [0.2, 0.85, 0.9], [0.2, 0.35, 0.9], [0.85, 0.3, 0.8], [0.95, 0.95, 0.95]];
const pp = (t) => t < 1.0 ? t : 2.0 - t;
const hsx = (x, y, seed) => (hashU32(x, y, seed) & 0xFFFF) / 65536;

/** One frame of the sample clip as Float64Array h*w*3 (0..1); n frames make the loop (n <= 0: 24). */
export function sampleFrame(frame, n, h, w) {
    // v1587: the cool blue vector look -- mirrors sample_frame in ph_fx_core.py op for op
    n = (n | 0) > 0 ? (n | 0) : 24;
    h = (h | 0) || SAMPLE_H; w = (w | 0) || SAMPLE_W;
    const f = (((frame | 0) % n) + n) % n, u = f / n, a = w / h, HZ = 0.62, rp = 0.16;
    const out = new Float64Array(h * w * 3);
    const bx = 0.15 + 0.7 * pp((u * 2.0) % 2.0);
    const bounce = Math.abs(psin(TWO_PI * 2.0 * u)), by = 0.52 - 0.25 * bounce;
    const u8 = Math.floor(u * 8.0), r = 0.09;
    const mn = Math.min(h, w), M = Math.floor(mn * 0.04), L = Math.floor(mn * 0.08);
    for (let y = 0; y < h; y++) {
        const Y = y / Math.max(h - 1, 1);
        for (let x = 0; x < w; x++) {
            const X = x / Math.max(w - 1, 1);
            let t = Y / HZ; t = t < 0 ? 0 : t > 1 ? 1 : t; t = t * t;
            let R = 0.01 + (0.04 - 0.01) * t, G = 0.02 + (0.16 - 0.02) * t, B = 0.07 + (0.34 - 0.07) * t;
            const px = (X - 0.72) * a / rp, py = (Y - 0.36) / rp, pd = px * px + py * py;
            const glow = Math.max(0.0, 1.0 - pd / 4.0) * 0.18;
            R = R + glow * 0.3; G = G + glow * 0.7; B = B + glow * 1.0;
            const disc = pd < 1.0;
            if (disc) {
                const pz = Math.sqrt(Math.max(0.0, 1.0 - pd)), plam = Math.max(0.0, px * -0.6 + py * -0.3 + pz * 0.74);
                const pv = 0.08 + 0.92 * plam, pb = (py + 1.0) * 5.0, pk = (pb - Math.floor(pb)) < 0.08 ? 0.75 : 1.0;
                R = 0.25 * pv * pk; G = 0.55 * pv * pk; B = 0.75 * pv * pk;
            }
            const ty = (Y - 0.36) - (X - 0.72) * a * 0.18, rx = (X - 0.72) * a / (rp * 1.9), ry = ty / (rp * 0.38), rr = rx * rx + ry * ry;
            if (Math.abs(rr - 1.0) < 0.12 && (!disc || ty > 0.0)) { R = 0.44; G = 0.68; B = 0.8; }
            if (hsx(x, y, 7) < 0.004 && Y < 0.5 && !disc) { const tw = (0.5 + 0.5 * hsx(x * 31 + y, f, 11)) * (1.0 - Y / 0.5); R = R + tw * 0.8; G = G + tw * 0.9; B = B + tw; }
            const hy = HZ - 0.08 * (0.5 + 0.5 * psin(X * TWO_PI * 1.5 + 1.0)) - 0.04 * (0.5 + 0.5 * psin(X * TWO_PI * 4.0 + 2.5));
            if (Y > hy && Y < HZ) {
                const hs = (HZ - Y) / 0.12; R = 0.02 + 0.03 * hs; G = 0.05 + 0.05 * hs; B = 0.10 + 0.08 * hs;
                if (Y < hy + 0.006) { R = 0.3; G = 0.9; B = 1.0; }
            }
            const gnd = Y >= HZ;
            if (gnd) {
                let gt = (Y - HZ) / (1.0 - HZ); gt = gt < 0 ? 0 : gt > 1 ? 1 : gt;
                const z = 1.0 / (Math.max(Y - HZ, 0.0) + 0.02);
                const vz = z * 0.15 + u, fz = vz - Math.floor(vz), vx = (X - 0.5) * z * 0.6 + 0.5, fx = vx - Math.floor(vx);
                const lf = 0.35 + 0.65 * gt;
                R = 0.01 + (0.02 - 0.01) * gt; G = 0.03 + (0.07 - 0.03) * gt; B = 0.07 + (0.14 - 0.07) * gt;
                if (fz < Math.min(0.0009 * z * z, 0.45) || Math.abs(fx - 0.5) < Math.min(0.0018 * z, 0.45)) { R = 0.25 * lf; G = 0.85 * lf; B = 1.0 * lf; }
                const sd = ((X - bx) * a / 0.11) * ((X - bx) * a / 0.11) + ((Y - 0.66) / 0.03) * ((Y - 0.66) / 0.03);
                if (sd < 1.0) { const dark = 1.0 - 0.5 * (1.0 - sd) * (1.0 - 0.6 * bounce); R = R * dark; G = G * dark; B = B * dark; }
            }
            if (X >= 0.08 && X < 0.16 && Y >= 0.30 && Y < HZ) {
                R = 0.03; G = 0.05; B = 0.09;
                if (X < 0.083 || X >= 0.157 || Y < 0.304) { R = 0.2; G = 0.6; B = 0.8; }
                const wx = (X - 0.08) / 0.08 * 4.0, wy = (Y - 0.30) / 0.32 * 10.0, fwx = wx - Math.floor(wx), fwy = wy - Math.floor(wy);
                const cell = Math.floor(wx) + Math.floor(wy) * 4.0;
                if (fwx > 0.25 && fwx < 0.75 && fwy > 0.3 && fwy < 0.7 && hsx(cell, u8, 23) < 0.45) { R = 0.45; G = 0.9; B = 1.0; }
            }
            const nx = (X - bx) * a / r, ny = (Y - by) / r, d2 = nx * nx + ny * ny;
            if (d2 < 1.0) {
                const nz = Math.sqrt(Math.max(0.0, 1.0 - d2));
                const lam = Math.max(0.0, nx * -0.45 + ny * -0.55 + nz * 0.70);
                let spec = lam * lam; spec = spec * spec; spec = spec * spec; spec = spec * spec;
                const bl = (ny + 1.0) * 3.0, mr = Math.abs(nx / Math.sqrt(Math.max(1.0 - ny * ny, 1e-6)));
                if ((bl - Math.floor(bl)) < 0.07 || mr < 0.05 || Math.abs(mr - 0.7) < 0.05) { const gl = 0.4 + 0.6 * lam; R = 0.6 * gl; G = 0.95 * gl; B = 1.0 * gl; }
                else { R = 0.15 * (0.2 + 0.8 * lam) + spec * 0.7; G = 0.45 * (0.2 + 0.8 * lam) + spec * 0.7; B = 0.85 * (0.2 + 0.8 * lam) + spec * 0.7; }
            }
            if (X >= 0.594 && X < 0.966 && Y >= 0.872 && Y < 0.958) { R = 0.3; G = 0.85; B = 1.0; }
            if (X >= 0.597 && X < 0.963 && Y >= 0.876 && Y < 0.954) { R = 0.01; G = 0.03; B = 0.07; }
            if (X >= 0.6 && X < 0.96 && Y >= 0.88 && Y < 0.95) { let ci = Math.floor((X - 0.6) / 0.045); ci = ci < 0 ? 0 : ci > 7 ? 7 : ci; R = SAMPLE_STRIP[ci][0]; G = SAMPLE_STRIP[ci][1]; B = SAMPLE_STRIP[ci][2]; }
            const xe = Math.min(x, (w - 1) - x), ye = Math.min(y, (h - 1) - y);
            if ((ye === M && xe >= M && xe < M + L) || (xe === M && ye >= M && ye < M + L)) { R = 0.35; G = 0.85; B = 1.0; }
            const slm = (y % 2 === 1 && !(X >= 0.6 && X < 0.96 && Y >= 0.88 && Y < 0.95)) ? 0.9 : 1.0;
            R = R * slm; G = G * slm; B = B * slm;
            const o = (y * w + x) * 3;
            out[o] = clamp01(R); out[o + 1] = clamp01(G); out[o + 2] = clamp01(B);
        }
    }
    return out;
}


// ============================================================================= v1237: more sample clips
export const SAMPLE_KINDS = ["synthwave", "pixel sprite", "portrait", "test card", "clouds", "noir", "film test, black and white", "film test, colour"];   // v1685: + the last two
const TEST_BARS = [[0.75, 0.75, 0.75], [0.75, 0.75, 0.0], [0.0, 0.75, 0.75], [0.0, 0.75, 0.0], [0.75, 0.0, 0.75], [0.75, 0.0, 0.0], [0.0, 0.0, 0.75]];
const ell = (X, Y, a, cx, cy, rx, ry) => { const dx = (X - cx) * a / rx, dy = (Y - cy) / ry; return dx * dx + dy * dy; };
const fmod = (x, m) => ((x % m) + m) % m;

function sampleSprite(f, n, h, w) {
    const u = f / n, cell = Math.max(1, Math.floor(Math.min(h, w) / 60.0));
    const cw = Math.floor((w + cell - 1) / cell), ch = Math.floor((h + cell - 1) / cell), hz = Math.floor(ch * 0.55);
    const ox = Math.floor(u * (cw + 20)) - 10, hw = Math.abs(pcos(TWO_PI * u)) * 3.0 + 1.0, ccx = Math.floor(cw * 0.75), ccy = hz - 9;
    const px = Math.floor(u * (cw + 14)) - 7, step = Math.floor(u * 8.0) % 2;
    const la0 = step === 0 ? 1 : 0, la1 = step === 0 ? 3 : 2, lb0 = step === 0 ? 3 : 4, lb1 = step === 0 ? 5 : 6;
    const bodyHead = (x, y) => { const sx = x - px; return sx >= 0 && sx < 6 && y >= hz - 14 && y < hz - 2; };
    const legs = (x, y) => { const sx = x - px; return y >= hz - 2 && y < hz && ((sx >= la0 && sx < la1) || (sx >= lb0 && sx < lb1)); };
    const bx0 = Math.floor(cw * 0.3);
    const C3 = new Float64Array(ch * cw * 3);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
        let R = 0.45, G = 0.70, B = 0.95;
        const tile = (Math.floor(x / 6) + Math.floor(y / 6)) % 2 === 0;
        if (y >= hz) { if (tile) { R = 0.36; G = 0.62; B = 0.30; } else { R = 0.30; G = 0.52; B = 0.26; } }
        if (y === hz) { R = 0.16; G = 0.30; B = 0.14; }
        const cxx = fmod(x - ox, cw + 20);
        if ((cxx >= 0 && cxx < 14 && y >= 6 && y < 10) || (cxx >= 3 && cxx < 11 && y >= 4 && y < 6)) { R = 1.0; G = 1.0; B = 1.0; }
        for (let i = 0; i < 4; i++) {
            const bx = bx0 + i * 7;
            if (x >= bx && x < bx + 6 && y >= hz - 18 && y < hz - 12) { R = 0.1; G = 0.08; B = 0.05; }
            if (x > bx && x < bx + 5 && y > hz - 18 && y < hz - 13) { if (i % 2 === 0) { R = 0.95; G = 0.6; B = 0.15; } else { R = 0.75; G = 0.42; B = 0.1; } }
        }
        const cd = ((x - ccx) / hw) * ((x - ccx) / hw) + ((y - ccy) / 3.5) * ((y - ccy) / 3.5);
        if (cd < 1.0) { R = 0.95; G = 0.8; B = 0.2; if (cd > 0.55) { R = 0.7; G = 0.5; B = 0.1; } }
        const sx = x - px;
        const body = sx >= 0 && sx < 6 && y >= hz - 9 && y < hz - 2, head = sx >= 0 && sx < 6 && y >= hz - 14 && y < hz - 9;
        const lg = legs(x, y);
        if (sx >= -1 && sx < 7 && y >= hz - 15 && y < hz + 1 && !(body || head || lg)) {
            const xm = fmod(x - 1, cw), xp = fmod(x + 1, cw), ym = fmod(y - 1, ch), yp = fmod(y + 1, ch);
            if (bodyHead(xm, y) || bodyHead(xp, y) || bodyHead(x, ym) || legs(x, ym) || bodyHead(x, yp)) { R = 0.05; G = 0.05; B = 0.08; }
        }
        if (body) { R = 0.2; G = 0.35; B = 0.8; }
        if (head) { R = 0.95; G = 0.8; B = 0.65; }
        if (sx >= 0 && sx < 6 && y === hz - 14) { R = 0.4; G = 0.22; B = 0.1; }
        if ((sx === 1 || sx === 4) && y === hz - 12) { R = 0.05; G = 0.05; B = 0.08; }
        if (lg) { R = 0.5; G = 0.3; B = 0.15; }
        const o = (y * cw + x) * 3; C3[o] = R; C3[o + 1] = G; C3[o + 2] = B;
    }
    const out = new Float64Array(h * w * 3);
    for (let y = 0; y < h; y++) { const cy = Math.floor(y / cell); for (let x = 0; x < w; x++) { const o = (cy * cw + Math.floor(x / cell)) * 3, q = (y * w + x) * 3; out[q] = clamp01(C3[o]); out[q + 1] = clamp01(C3[o + 1]); out[q + 2] = clamp01(C3[o + 2]); } }
    return out;
}

// v1613: black and white, film noir -- the venetian blind light, the man in the hat (ph_fx_core.py sample_noir)
function sampleNoir(f, n, h, w) {
    const u = f / n, a = w / h, out = new Float64Array(h * w * 3);
    const sway = 0.006 * psin(TWO_PI * u), hy = 0.42 + 0.004 * psin(TWO_PI * u + 1.0);
    for (let y = 0; y < h; y++) { const Y = y / Math.max(h - 1, 1); for (let x = 0; x < w; x++) {
        const X = x / Math.max(w - 1, 1);
        let L = 0.08 + 0.05 * (1.0 - Y);
        L = L + 0.07 * Math.max(0.0, 1.0 - ell(X, Y, a, 0.38, 0.35, 0.55, 0.65));
        const q = X - 0.25 * Y, patch = q > 0.12 && q < 0.58 && Y > 0.04 && Y < 0.86;
        const v = (Y + 0.22 * X + sway) * 19.0, slat = (v - Math.floor(v)) < 0.48;
        const lit = 0.66 * (1.0 - 0.45 * Y);
        if (patch && slat) L = L + lit;
        if (Y > 0.88) L = L * 0.55;
        const dx = Math.abs(X - 0.68) * a;
        const crown = dx < 0.036 + 0.12 * (Y - (hy - 0.18)) && Y > hy - 0.18 && Y < hy - 0.11 && !(ell(X, Y, a, 0.68, hy - 0.18, 0.014, 0.007) < 1.0);
        const brim = ell(X, Y, a, 0.68, hy - 0.108, 0.115, 0.014) < 1.0;
        const head = ell(X, Y, a, 0.68, hy - 0.055, 0.04, 0.062) < 1.0;
        const neck = dx < 0.024 && Y > hy - 0.01 && Y < hy + 0.05;
        const t = Math.min(1.0, Math.max(0.0, (Y - (hy + 0.04)) / 0.075));
        const coat = Y > hy + 0.04 && dx < 0.045 + 0.085 * (1.0 - (1.0 - t) * (1.0 - t)) + 0.06 * Math.max(0.0, Y - (hy + 0.2));
        if (crown || brim || head || neck || coat) L = 0.02;
        const d2 = Math.min(1.0, ell(X, Y, a, 0.5, 0.5, 0.78, 0.72));
        L = L * (1.0 - 0.45 * d2);
        const o = (y * w + x) * 3, c = clamp01(L); out[o] = c; out[o + 1] = c; out[o + 2] = c;
    } }
    return out;
}
function samplePortrait(f, n, h, w) {
    const u = f / n, a = w / h, out = new Float64Array(h * w * 3);
    const bob = 0.01 * psin(TWO_PI * u), hy = 0.45 + bob, blink = (u >= 0.5 && u < 0.56) ? 0.15 : 1.0;
    for (let y = 0; y < h; y++) { const Y = y / Math.max(h - 1, 1); for (let x = 0; x < w; x++) {
        const X = x / Math.max(w - 1, 1);
        let R = 0.35 + (0.15 - 0.35) * Y, G = 0.38 + (0.16 - 0.38) * Y, B = 0.45 + (0.20 - 0.45) * Y;
        const spot = Math.max(0.0, 1.0 - ell(X, Y, a, 0.5, 0.45, 0.45, 0.5)) * 0.25;
        R = R + spot; G = G + spot; B = B + spot;
        if (ell(X, Y, a, 0.5, 0.98 + bob, 0.34, 0.22) < 1.0) { R = 0.55; G = 0.15; B = 0.2; }
        if (Math.abs(X - 0.5) * a < 0.06 && Y > hy + 0.18 && Y < hy + 0.36) { R = 0.82; G = 0.64; B = 0.52; }
        const nx = (X - 0.5) * a / 0.17, ny = (Y - hy) / 0.24, d2 = nx * nx + ny * ny, face = d2 < 1.0;
        if (face) {
            const nz = Math.sqrt(Math.max(0.0, 1.0 - d2)), lam = Math.max(0.0, nx * -0.4 + ny * -0.5 + nz * 0.77);
            let spec = lam * lam; spec = spec * spec; spec = spec * spec;
            R = 0.93 * (0.45 + 0.55 * lam) + spec * 0.25; G = 0.75 * (0.45 + 0.55 * lam) + spec * 0.25; B = 0.62 * (0.45 + 0.55 * lam) + spec * 0.25;
            for (const sgn of [-1.0, 1.0]) R = R + Math.max(0.0, 1.0 - ell(X, Y, a, 0.5 + sgn * 0.09, hy + 0.07, 0.06, 0.04)) * 0.1;
        }
        if (ell(X, Y, a, 0.5, hy + 0.07, 0.013, 0.03) < 1.0 && X > 0.5) { R = R * 0.85; G = G * 0.8; B = B * 0.8; }
        if (ell(X, Y, a, 0.5, hy + 0.15, 0.045, 0.012) < 1.0) { R = 0.7; G = 0.3; B = 0.3; }
        const hair = ell(X, Y, a, 0.5, hy - 0.08, 0.19, 0.2) < 1.0 && (Y < hy - 0.12 || Math.abs(X - 0.5) * a > 0.145) && Y < hy + 0.05;
        if (hair) { R = 0.2; G = 0.12; B = 0.08; if (ell(X, Y, a, 0.47, hy - 0.2, 0.08, 0.03) < 1.0) { R = 0.35; G = 0.22; B = 0.14; } }
        for (const sgn of [-1.0, 1.0]) {
            const ex = 0.5 + sgn * 0.065, white = ell(X, Y, a, ex, hy - 0.02, 0.03, 0.016 * blink) < 1.0;
            if (white) {
                R = 0.97; G = 0.97; B = 0.95;
                if (ell(X, Y, a, ex, hy - 0.02, 0.014, 0.014) < 1.0) { R = 0.3; G = 0.5; B = 0.6; }
                if (ell(X, Y, a, ex, hy - 0.02, 0.006, 0.006) < 1.0) { R = 0.05; G = 0.05; B = 0.05; }
            }
            if (Math.abs((X - ex) * a) < 0.038 && Y > hy - 0.065 && Y < hy - 0.055) { R = 0.2; G = 0.12; B = 0.08; }
        }
        const o = (y * w + x) * 3; out[o] = clamp01(R); out[o + 1] = clamp01(G); out[o + 2] = clamp01(B);
    } }
    return out;
}

function sampleTestcard(f, n, h, w) {
    const u = f / n, a = w / h, out = new Float64Array(h * w * 3), ang = TWO_PI * u, hx = pcos(ang), hyv = psin(ang);
    for (let y = 0; y < h; y++) { const Y = y / Math.max(h - 1, 1); for (let x = 0; x < w; x++) {
        const X = x / Math.max(w - 1, 1);
        let bi = Math.floor(X * 7.0); bi = bi < 0 ? 0 : bi > 6 ? 6 : bi;
        let R = TEST_BARS[bi][0], G = TEST_BARS[bi][1], B = TEST_BARS[bi][2];
        if (Y >= 0.6 && Y < 0.72) { const v = Math.min(Math.floor(X * 11.0) / 10.0, 1.0); R = v; G = v; B = v; }
        if (Y >= 0.72 && Y < 0.84) { R = X; G = X; B = X; }
        if (Y >= 0.84) { let k = Math.floor(X * 4.0); k = (k < 0 ? 0 : k > 3 ? 3 : k) + 1; const fv = (Math.floor(x / k) % 2) === 0 ? 1.0 : 0.0; R = fv; G = fv; B = fv; }
        const dx = (X - 0.5) * a, dy = Y - 0.5, d = Math.sqrt(dx * dx + dy * dy);
        const ring = Math.abs(d - 0.3) < 0.006, cross = (x === Math.floor(w / 2) || y === Math.floor(h / 2)) && d < 0.3;
        const hand = Math.abs(dx * hyv - dy * hx) < 0.005 && (dx * hx + dy * hyv) > 0.0 && d < 0.3;
        if (ring || cross || hand) { R = 1.0 - R; G = 1.0 - G; B = 1.0 - B; }
        const o = (y * w + x) * 3; out[o] = clamp01(R); out[o + 1] = clamp01(G); out[o + 2] = clamp01(B);
    } }
    return out;
}

function sampleClouds(f, n, h, w) {
    const sc = Math.max(h, w) * 0.5, out = new Float64Array(h * w * 3);
    const A = loopNoise(h, w, sc, 2.0, f, n, 41), Bn = loopNoise(h, w, sc * 0.4, 2.0, f, n, 42), Cn = loopNoise(h, w, sc * 0.16, 2.0, f, n, 43);
    for (let y = 0; y < h; y++) { const Y = y / Math.max(h - 1, 1), dim = 0.75 + 0.25 * Y; for (let x = 0; x < w; x++) {
        const i = y * w + x, v = (A[i] + Bn[i] * 0.5 + Cn[i] * 0.25) / 1.75;
        let t = (v - 0.35) / 0.4; t = t < 0 ? 0 : t > 1 ? 1 : t; t = t * t * (3.0 - 2.0 * t);
        out[i * 3] = clamp01((0.1 + (1.0 - 0.1) * t) * dim); out[i * 3 + 1] = clamp01((0.2 + (1.0 - 0.2) * t) * dim); out[i * 3 + 2] = clamp01((0.5 + (1.0 - 0.5) * t) * dim);
    } }
    return out;
}

// v1685: the two quiet pictures film wear is judged on (sample_wear of nodes/ph_fx_core.py, op for op)
export const WEAR_BW = "film test, black and white", WEAR_COLOUR = "film test, colour";
const WEAR_HILLS_BW = [[0.47, 0.05, 1.1, 61, 0.03, [0.3, 0.3, 0.3], [0.33, 0.33, 0.33], 0.16], [0.57, 0.06, 0.8, 71, 0.022, [0.262, 0.262, 0.262], [0.3, 0.3, 0.3], 0.17], [0.7, 0.05, 0.6, 81, 0.024, [0.215, 0.215, 0.215], [0.25, 0.25, 0.25], 0.2], [0.88, 0.045, 0.6, 91, 0.022, [0.18, 0.18, 0.18], [0.17, 0.17, 0.17], 0.2]];
const WEAR_HILLS_COLOUR = [[0.5, 0.04, 1.2, 62, 0.022, [0.64, 0.5, 0.45], [0.72, 0.57, 0.48], 0.13], [0.58, 0.055, 0.9, 72, 0.021, [0.5, 0.405, 0.395], [0.61, 0.49, 0.44], 0.15], [0.69, 0.06, 0.7, 82, 0.022, [0.345, 0.3, 0.315], [0.445, 0.38, 0.37], 0.17], [0.87, 0.05, 0.6, 92, 0.02, [0.245, 0.222, 0.24], [0.215, 0.198, 0.215], 0.18]];
const wave1 = (t, seed) => { const i = Math.floor(t), f = t - i, s = f * f * (3.0 - 2.0 * f), a = (hashU32(i, 0, seed) & 0xFFFFFF) / 16777216.0, b = (hashU32(i + 1, 0, seed) & 0xFFFFFF) / 16777216.0; return a + (b - a) * s; };
const soft01 = (t) => { t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3.0 - 2.0 * t); };
const WEAR_SKY = [[0.300, 0.520, 0.800], [0.360, 0.470, 0.610], [0.450, 0.480, 0.470]], WEAR_GLOW = [0.55, 0.42, 0.22], WEAR_WIDE = [1.0, 0.70, 0.40], WEAR_DISC = [0.50, 0.62, 0.62], WEAR_LIT = [1.0, 0.62, 0.30];

function sampleWear(f, n, h, w, colour) {
    const u = f / n, a = w / h, br = psin(TWO_PI * u), out = new Float64Array(h * w * 3), N = loopNoise(h, w, Math.max(h, w) * 0.45, 0.4, f, n, 51);
    const hills = colour ? WEAR_HILLS_COLOUR : WEAR_HILLS_BW, lines = hills.map(([y0, amp, fr, sd], j) => {
        const L = new Float64Array(w);                     // a hill's line, column by column
        for (let x = 0; x < w; x++) {
            const t = x / Math.max(w - 1, 1) * a + 3.0;
            const r = (wave1(t * fr, sd) - 0.5) * 1.5 + (wave1(t * fr * 2.7, sd + 1) - 0.5) * 0.5 + (wave1(t * fr * 7.3, sd + 2) - 0.5) * 0.16 + ((wave1(t * 19.0, sd + 3) - 0.5) * 0.030 + (wave1(t * 53.0, sd + 4) - 0.5) * 0.016) * j;
            L[x] = y0 - amp * r;
        }
        return L;
    });
    const C = [0, 0, 0];
    for (let y = 0; y < h; y++) { const Y = y / Math.max(h - 1, 1); for (let x = 0; x < w; x++) {
        const X = x / Math.max(w - 1, 1), i = y * w + x, mist = N[i] - 0.5;
        const dx = colour ? X * a - 0.64 * a : (X - 0.36) * a, dy = colour ? Y - 0.455 : Y - 0.375, d2 = dx * dx + dy * dy;
        if (colour) {
            const t = soft01(Y / 0.52), up = Math.min(1.0, Y / 0.30);
            const glow = (0.30 + 0.012 * br) / (1.0 + d2 / 0.020), wide = 0.10 / (1.0 + d2 / 0.16), disc = 0.34 * soft01((0.034 - Math.sqrt(d2)) / 0.012 + 0.5);
            for (let c = 0; c < 3; c++) { const [c0, c1, c2] = WEAR_SKY[c]; C[c] = c0 + (c1 - c0) * up + (c2 - c1) * t * t + glow * WEAR_GLOW[c] + wide * WEAR_WIDE[c] + disc * WEAR_DISC[c]; C[c] = C[c] + 0.045 * mist; }
        } else {
            let L = 0.300 + 0.070 * soft01(Y / 0.5) + (0.045 + 0.002 * br) / (1.0 + d2 / 0.045) + 0.040 * mist;
            L = L + 0.050 * soft01((0.036 - Math.sqrt(d2)) / 0.016 + 0.5);
            C[0] = L; C[1] = L; C[2] = L;
        }
        for (let j = 0; j < hills.length; j++) {
            const H = hills[j], q = Y - lines[j][x], m = soft01(q / H[4] + 0.5);
            if (m === 0) continue;
            const k = soft01(q / H[7]), lit = colour ? (0.10 - 0.02 * j) / (1.0 + dx * dx / 0.12) * (1.0 - k) : 0;
            for (let c = 0; c < 3; c++) { const tp = H[5][c], lo = H[6][c];
                C[c] = colour ? C[c] + (tp + (lo - tp) * k + lit * WEAR_LIT[c] + 0.03 * mist - C[c]) * m : C[c] + (tp + (lo - tp) * k + 0.025 * mist - C[c]) * m; }
        }
        const vg = 1.0 - (colour ? 0.20 : 0.28) * Math.min(1.0, ell(X, Y, a, 0.5, 0.48, 0.95, 0.85)), di = ((hashU32(x, y, 57) & 0xFFFFFF) / 16777216.0 + (hashU32(x, y, 58) & 0xFFFFFF) / 16777216.0 - 1.0) * (2.7 / 255.0);   // v1686: WEAR_GRAIN
        for (let c = 0; c < 3; c++) out[i * 3 + c] = clamp01(C[c] * vg + di);
    } }
    return out;
}

const sampleSynthwave = sampleFrame;
/** One frame of the sample clip `kind` as Float64Array h*w*3 (0..1); n frames make the loop. */
export function sampleFrameOf(frame, n, h, w, kind) {
    if (!SAMPLE_KINDS.includes(kind) || kind === "synthwave") return sampleSynthwave(frame, n, h, w);
    n = (n | 0) > 0 ? (n | 0) : 24;
    h = (h | 0) || SAMPLE_H; w = (w | 0) || SAMPLE_W;
    const f = (((frame | 0) % n) + n) % n;
    if (kind === "pixel sprite") return sampleSprite(f, n, h, w);
    if (kind === "portrait") return samplePortrait(f, n, h, w);
    if (kind === "test card") return sampleTestcard(f, n, h, w);
    if (kind === "noir") return sampleNoir(f, n, h, w);
    if (kind === WEAR_BW || kind === WEAR_COLOUR) return sampleWear(f, n, h, w, kind === WEAR_COLOUR);
    return sampleClouds(f, n, h, w);
}
