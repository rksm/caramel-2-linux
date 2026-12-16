{
  description = "Caramel-2 text-to-speech Linux harness (PyTorch: CPU, NVIDIA CUDA, AMD ROCm)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in
    {
      packages = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          pkgsCuda = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              nvidia.acceptLicense = true;
            };
          };
          pkgsRocm = import nixpkgs {
            inherit system;
            config = {
              rocmSupport = true;
            };
          };

          mkCaramel = { p, torchPkg, nameSuffix ? "" }:
            let
              pyEnv = p.python3.withPackages (ps: [
                torchPkg
                ps.safetensors
                ps.tokenizers
                ps.scipy
                ps.soundfile
                ps.numpy
                ps.huggingface-hub
              ]);
            in
            p.stdenv.mkDerivation {
              pname = "caramel-2-linux${nameSuffix}";
              version = "0.1.0";
              src = self;

              nativeBuildInputs = [ p.makeWrapper ];

              installPhase = ''
                runHook preInstall
                mkdir -p $out/share/caramel-2 $out/bin
                cp caramel.py web.py LICENSE NOTICE $out/share/caramel-2/

                makeWrapper ${pyEnv}/bin/python3 $out/bin/caramel \
                  --add-flags "$out/share/caramel-2/caramel.py" \
                  --prefix PATH : "${p.lib.makeBinPath [ p.ffmpeg p.curl ]}"

                makeWrapper ${pyEnv}/bin/python3 $out/bin/caramel-web \
                  --add-flags "$out/share/caramel-2/web.py" \
                  --prefix PATH : "${p.lib.makeBinPath [ p.ffmpeg p.curl ]}"

                makeWrapper ${pyEnv}/bin/python3 $out/bin/caramel-download \
                  --add-flags "$out/share/caramel-2/caramel.py --download" \
                  --prefix PATH : "${p.lib.makeBinPath [ p.ffmpeg p.curl ]}"

                runHook postInstall
              '';

              meta = with p.lib; {
                description = "Caramel-2 1.1B expressive text-to-speech model (Linux PyTorch port)";
                license = licenses.asl20;
                mainProgram = "caramel";
              };
            };

          cpuPkg = mkCaramel {
            p = pkgs;
            torchPkg = pkgs.python3Packages.torch;
          };
          cudaPkg = mkCaramel {
            p = pkgsCuda;
            torchPkg = pkgsCuda.python3Packages.torchWithCuda;
            nameSuffix = "-cuda";
          };
          rocmPkg = mkCaramel {
            p = pkgsRocm;
            torchPkg = pkgsRocm.python3Packages.torchWithRocm;
            nameSuffix = "-rocm";
          };
        in
        {
          default = cpuPkg;
          caramel = cpuPkg;
          caramel-cuda = cudaPkg;
          caramel-rocm = rocmPkg;
        }
      );

      apps = forAllSystems (system:
        let
          pkgs = self.packages.${system};
        in
        {
          default = { type = "app"; program = "${pkgs.caramel}/bin/caramel"; };
          caramel = { type = "app"; program = "${pkgs.caramel}/bin/caramel"; };
          web = { type = "app"; program = "${pkgs.caramel}/bin/caramel-web"; };
          download = { type = "app"; program = "${pkgs.caramel}/bin/caramel-download"; };

          caramel-cuda = { type = "app"; program = "${pkgs.caramel-cuda}/bin/caramel"; };
          web-cuda = { type = "app"; program = "${pkgs.caramel-cuda}/bin/caramel-web"; };

          caramel-rocm = { type = "app"; program = "${pkgs.caramel-rocm}/bin/caramel"; };
          web-rocm = { type = "app"; program = "${pkgs.caramel-rocm}/bin/caramel-web"; };
        }
      );

      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          pkgsCuda = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              nvidia.acceptLicense = true;
            };
          };
          pkgsRocm = import nixpkgs {
            inherit system;
            config = {
              rocmSupport = true;
            };
          };
          mkShellFor = p: torchPkg: p.mkShell {
            packages = [
              (p.python3.withPackages (ps: [
                torchPkg
                ps.safetensors
                ps.tokenizers
                ps.scipy
                ps.soundfile
                ps.numpy
                ps.huggingface-hub
              ]))
              p.ffmpeg
            ];
          };
        in
        {
          default = mkShellFor pkgs pkgs.python3Packages.torch;
          cuda = mkShellFor pkgsCuda pkgsCuda.python3Packages.torchWithCuda;
          rocm = mkShellFor pkgsRocm pkgsRocm.python3Packages.torchWithRocm;
        }
      );
    };
}
