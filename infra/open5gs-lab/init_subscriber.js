// Seed StormSlice-5G Rescue UAV Subscriber into Open5GS MongoDB
// PLMN 999-70 (3GPP standard isolated lab test PLMN) | IMSI: 999700000000114
// QoS Profile: 5QI=70 (Mission-Critical Data), ARP Priority=1, Pre-emption Capability=MAY_PREEMPT
db = db.getSiblingDB("open5gs");

db.subscribers.updateOne(
  { imsi: "999700000000114" },
  {
    $set: {
      schema_version: 1,
      imsi: "999700000000114",
      msisdn: ["84980000114"],
      imeisv: "4370816125816151",
      mme_host: [],
      mme_realm: [],
      purge_flag: [],
      security: {
        k: "465B5CE8B199B49FAA5F0A2EE238A6BC",
        amf: "8000",
        op: null,
        opc: "E8ED289DEBA952E4283B54E88E6183CA",
        sqn: NumberLong(32),
      },
      ambr: {
        downlink: { value: 1, unit: 3 }, // 1 Gbps
        uplink: { value: 1, unit: 3 },
      },
      slice: [
        {
          sst: 1,
          default_indicator: true,
          session: [
            {
              name: "internet",
              type: 3, // IPv4v6
              pcc_rule: [],
              ambr: {
                downlink: { value: 1, unit: 3 },
                uplink: { value: 1, unit: 3 },
              },
              qos: {
                index: 70, // 3GPP TS 23.501 5QI=70 Mission-Critical Data
                arp: {
                  priority_level: 1,
                  pre_emption_capability: 2,    // MAY_PREEMPT
                  pre_emption_vulnerability: 1, // NOT_PREEMPTABLE
                },
              },
            },
          ],
        },
      ],
      access_restriction_data: 32,
      subscriber_status: 0,
      network_access_mode: 0,
      subscribed_rau_tau_timer: 12,
    },
  },
  { upsert: true }
);
print("STORMSLICE_SUBSCRIBER_PROVISIONED: imsi-999700000000114 (5QI=70, ARP=1)");
