set -e; R2=/root/autodl-tmp/arl/r2; cd $R2/_up; md5sum up20b.tar.xz | cut -c1-32
md5sum $R2/finrl_v11/fin_generate.py $R2/finrl_v11/fin_rewards.py $R2/finrl_v11/run_finrl.sh $R2/finrl_full/fin_bigsft.py | cut -c1-8 | tr '\n' ' '; echo
[ -e $R2/finrl_rob ] && { echo 'finrl_rob exists'; exit 1; }
mkdir -p up20 && cd up20 && tar -xJf ../up20a.tar.xz && tar -xJf ../up20b.tar.xz && md5sum -c ../MD5_UP20.txt | grep -c OK
cd $R2 && cp -a finrl_v11 finrl_rob && cp finrl_fault/fin_perturb.py _up/up20/a/fin_trainfault.py finrl_rob/ && (cd finrl_rob && patch -p1 < ../_up/up20/a/rob.patch && md5sum -c ../_up/up20/a/MD5_ROB.txt)
cp finrl_full/fin_bigsft.py _up/up20/fin_bigsft.py.089e60c9.bak && cp finrl_fault/fin_perturb.py _up/up20/b/fin_sftfault.py finrl_full/ && (cd finrl_full && patch -p1 < ../_up/up20/b/bigsft.patch && md5sum -c ../_up/up20/b/MD5_FULL.txt)
cp _up/up20/b/gen_replay.py bench/ && (cd bench && md5sum -c ../_up/up20/b/MD5_BENCH.txt)
(cd finrl_v11 && md5sum -c --quiet MD5_V11.txt && echo V11_INTACT)
echo INSTALL_OK
