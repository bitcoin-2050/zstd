# Frames written by the zstd program

- Program: `*** Zstandard CLI (64-bit) v1.5.7, by Yann Collet ***`, SHA-256 `aff8169fb421bb925fb16c44a7e0143fa2c7a941dc45cce76b15062a2ce54917`.
- `manifest.tsv` gives the command that wrote each file.
- The inputs are not kept: the tests make them again from their seeds (`tests/support/inputs.rs`), and `cargo run --example write_inputs <folder>` writes them.

Size and XXH64 of each input:

```text
empty	0	ef46db3751d8e999
one-byte	1	f146d7bf5f35570b
text-1k	1000	0d5c8bafd58c7bd7
text-150k	150000	d2498cb91720f5bc
text-block-exact	131072	cc02aaead3aa792d
text-block-plus-one	131073	7f95e82707b8b328
random-20k	20000	5a0160e0acb57347
runs-300k	300000	f029d792523cc7c5
records-40k	40000	1725ff75d0e7babd
mixed-80k	80000	15299f4de6dd1145
dictionary-samples	200000	6980d204acf57cd1
raw-dictionary	4000	a1a8d065257c82af
far-repeat-8m	8519680	c76d051b28076a39
```

SHA-256 of each file:

```text
8fc9a712cc7b4eaff5e082c21f20620a2226994b9989c0b22006f30db6b844d5  ./concatenated.zst
f96deff1816083fdff8bc3e46c3fe6ca46a6bb49f4d5a00627616c13237a512c  ./empty.l1.zst
f96deff1816083fdff8bc3e46c3fe6ca46a6bb49f4d5a00627616c13237a512c  ./empty.l19.zst
f96deff1816083fdff8bc3e46c3fe6ca46a6bb49f4d5a00627616c13237a512c  ./empty.l3.zst
f96deff1816083fdff8bc3e46c3fe6ca46a6bb49f4d5a00627616c13237a512c  ./empty.l9.zst
3f2d1fa9e5d6fdc1647ec2b5b28eae904fd3900b4a6f73fd79790dd7393494c6  ./far-repeat-8m.l22.zst
8a61617a0d893b64220f384f0a6e93d5e33f9c383a5e45b7a8b3b4154c8ac187  ./mixed-80k.l1.zst
80e99cf8b3a1594c34b26da18bd035c1a404869f1d85caa863ef9fb3e580e707  ./mixed-80k.l19.zst
e5a2910d345f969124d579669d689fb08b19a95f1a053d8aa813bac3fb973bee  ./mixed-80k.l3-long27-stdin.zst
6ae06247ea291c695c2021c9b7afa656f48ba4175d84ef5cc7dc4676a42afba7  ./mixed-80k.l3.zst
0c90ee20fce48281b9a8b5ded096497cd30bd63318dd404f8d284748ed964c61  ./mixed-80k.l9.zst
b3ace51c5097625bd077e3b3f652011c57d2b85838f61b1da82a9bef06e4af0e  ./one-byte.l1.zst
b3ace51c5097625bd077e3b3f652011c57d2b85838f61b1da82a9bef06e4af0e  ./one-byte.l19.zst
b3ace51c5097625bd077e3b3f652011c57d2b85838f61b1da82a9bef06e4af0e  ./one-byte.l3.zst
b3ace51c5097625bd077e3b3f652011c57d2b85838f61b1da82a9bef06e4af0e  ./one-byte.l9.zst
8ec66ecefbe658f3b01ecb060db0b9c4b4166ca0ebec2fa72e1080e7d67956b6  ./random-20k.l1.zst
8ec66ecefbe658f3b01ecb060db0b9c4b4166ca0ebec2fa72e1080e7d67956b6  ./random-20k.l19.zst
8ec66ecefbe658f3b01ecb060db0b9c4b4166ca0ebec2fa72e1080e7d67956b6  ./random-20k.l3.zst
8ec66ecefbe658f3b01ecb060db0b9c4b4166ca0ebec2fa72e1080e7d67956b6  ./random-20k.l9.zst
413b3c3975607dcef492eff26ac65d970e03e06af91b7a937916d0c8e53ef258  ./records-40k.l1.zst
5be901dcf472537244461aff266fc609a155e0d8658072f902d571cafd4209cc  ./records-40k.l19-dict.zst
8a42d2826c5252985bc99e82db7569cc0d8816fcdb2727af98225280b69b8a91  ./records-40k.l19.zst
c7aef92f98e93bc0dffde09c5238289454c7a78113f6d89219c8f7f12c3ed658  ./records-40k.l22.zst
c2a370fc9c9d55d28aa64ff437914e50068611e1819874f98cd60560289187bf  ./records-40k.l3-dict-no-id.zst
33cad09cc49e64a624bd98ae0a542d2d888866fe5896dadbeab95aabd97e948a  ./records-40k.l3-dict.zst
c3408d5f3a2669e7dcd0b9d39c4efc267ebb9899319e85d9b1b09e9e2d12ef1f  ./records-40k.l3-raw-dict.zst
1db0de15e653cefad05941a2cd63847e074085eca25193fa8248e65affcd5300  ./records-40k.l3.zst
c08b40d1a2df82253c178a823f811a466b04b07f557ba8f17b5be09aea1f0c39  ./records-40k.l9.zst
b91cae7b516a3a5dc90a782afbb46d6e6adca1bcbc444f36f00e4387022c086d  ./runs-300k.l1.zst
6170a5575f80f8fb067086c95e9657a344d4b89207d8bf0966edbc92ce46b42a  ./runs-300k.l19.zst
3dd363f82ddade16c325bdc3c36c9273c1660f493983da3010864add9e77df98  ./runs-300k.l3.zst
dfa9096e7c680dbd1fe462efac1c30b26b01d9c392b746fb89e826c3cdeb9d23  ./runs-300k.l9.zst
0b22a33dbb7895f09295fd4294dcb5ed65c3beb95976007a23560562e9cb1b04  ./skippable.zst
e95caf079681ef9ac10415173e255fac1cf11a7ac6fc448b04436a3d66a0f768  ./text-150k.l1.zst
a1ecd20ed873d10c07f59bfa8da894227793e7d52a566de1d077f1026afd304a  ./text-150k.l19-long27-stdin.zst
f6581a4e0d729145039360704832c76ad76847deed1ca8b366e86f8576626325  ./text-150k.l19.zst
7a89c6a985f0f2958984cddc7d1b7de4b80d843a0cef6f097a0487ac74f887a9  ./text-150k.l3-no-check.zst
3f577386f7a5cbe1737052e92b5a1b8992a56e20e27a9defa0c1ab380bf61566  ./text-150k.l3.zst
8bbd1353d7703dd1ac9422481a17b0aedef16fa69ced1c386781625ed68b5f11  ./text-150k.l9.zst
fd0c8d0e08704b165ad8c85df704c5ae790e43565280d94621de0dd86ab47f2a  ./text-1k.l1.zst
f4015836cae93890b745b89f17aa3bf14bf9c2dfff1be1997996ec0c85ce72a3  ./text-1k.l19.zst
0690583cfb1924e992ddb88cf9df891ae3f49c94f59e408e4ed36867c7f62d95  ./text-1k.l3.zst
e83c942e7d15e0e1bedc787faf8aeca405112913d931df5779a0c59ad21c5902  ./text-1k.l9.zst
8e38b19d4ed5a173a3e4b5a404b7ad84ff1bb7b545c22876e5cd175ab1c17006  ./text-block-exact.l1.zst
2fdd8fcc8238824a134f8117ebf4d8bb7fcf5fa8ae2defdfd0f00ac5f8ca591c  ./text-block-exact.l19.zst
232166853e0168deed02ed26add35a575e4ff48294fc57f2c6df960d4cffeb78  ./text-block-exact.l3.zst
6a43e2c7e709d878a3522cf8ab53d8f31c55257680931009d741bce45f57af53  ./text-block-exact.l9.zst
fbb5c8c7e023c883c4358bc3b702704a06d995b6cd90c53944a67d4589f6eeca  ./text-block-plus-one.l1.zst
b714ff77cb0cdbbd6d6824cd0fe4781ab3d2addc89dc10e4784a6922cb91fa52  ./text-block-plus-one.l19.zst
286e21646621975ba00927278e94a115f3e1f3f6f76cc4dad318b8b11be1dc11  ./text-block-plus-one.l3.zst
795d59c96bc1189ecb4d5a95b953f07570f191ca325ff2054ca64574845acebb  ./text-block-plus-one.l9.zst
dc45fc0c4373a58b63f1936acd237758fdab718592a27136a01faf9472ac1eaf  ./raw-content.dict
bd53e9b133bb4116f407249e528478304c4f04c7d529b5cb131d4f686e647d41  ./records.dict
```
