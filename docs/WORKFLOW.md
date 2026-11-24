# Workflow

The whole system on one page, coloured by status. It is updated in the same pull request as the change it
describes, so the GitHub history of this file is the diff between versions. Terms are defined in
[`GLOSSARY.md`](../GLOSSARY.md), details in [`DESIGN.md`](DESIGN.md).

**Legend:** green = done · yellow = in progress · red = blocked · grey = not started · `#n` = GitHub issue

```mermaid
flowchart TD
    subgraph SETUP["Setup (once per machine)"]
        install["Install<br/>uv + requirements + overrides<br/>#1 #2"]
        robot["Robot interface<br/>follower, any LeRobot leader, glide<br/>#3 #14"]
        kin["Kinematics<br/>SO-101 FK / IK<br/>#4"]
        lens["External Camera lens calibration<br/>#5"]
        handeye["Hand-eye calibration<br/>wrist lens, camera poses, table, joint offsets<br/>#6"]
        install --> robot --> kin --> handeye
        lens --> handeye
    end

    subgraph SPIKES["Spikes (measure before building)"]
        dino["DINOv2 speed on CPU<br/>#7"]
        iktime["IK solve time<br/>#8"]
        stereo["Wrist stereo height accuracy<br/>#9"]
        bgdiff["Background difference on real images<br/>#10"]
    end

    subgraph TEACH["Teaching"]
        empty["Empty Scene<br/>once per session"]
        place["Place objects<br/>outside the Scan Zone"]
        detect["Find objects<br/>background difference"]
        name["Name or delete objects<br/>add missed ones"]
        scan["Height scan<br/>wrist stereo, once per object"]
        record["Record Demonstration<br/>glide to leader, teleop, Enter start/stop"]
        split["Split into Steps<br/>gripper hold events"]
        roles["Assign roles<br/>Picked Object, Place Target"]
        store["Store Key Poses, place pose,<br/>object-in-gripper offset"]
        review["Review: keep or discard<br/>guidance for the next Demonstration"]
        empty --> place --> detect --> name --> scan --> record --> split --> roles --> store --> review
        review -->|another Demonstration| place
    end

    subgraph EXEC["Execution"]
        xempty["Empty Scene<br/>once per session"]
        xdetect["Detect and match objects<br/>background difference + DINOv2"]
        variant["Choose Pick Variant per Step<br/>nearest Demonstration whose IK succeeds"]
        move["Move as soon as the first<br/>pre-pick IK is solved"]
        pick["Pick"]
        miss{"Pick Miss?"}
        recover["Recover: lift, wrist DINOv2 match,<br/>External Camera fallback, 2 retries"]
        xplace["Place"]
        next{"More Steps?"}
        done(["Done"])
        xempty --> xdetect --> variant --> move --> pick --> miss
        miss -->|yes| recover --> pick
        miss -->|no| xplace --> next
        next -->|yes| variant
        next -->|no| done
    end

    SETUP --> TEACH
    SPIKES -.->|numbers feed the design| TEACH
    TEACH -->|Skill| EXEC

    classDef done fill:#c8e6c9,stroke:#2e7d32,color:#000
    classDef doing fill:#fff59d,stroke:#f9a825,color:#000
    classDef blocked fill:#ffcdd2,stroke:#c62828,color:#000
    classDef todo fill:#eeeeee,stroke:#9e9e9e,color:#000

    class install,robot,kin,lens done
    class handeye,iktime doing
    class dino,stereo,bgdiff todo
    class empty,place,detect,name,scan,record,split,roles,store,review todo
    class xempty,xdetect,variant,move,pick,miss,recover,xplace,next,done todo
```

## Status notes

| Step | Status | Note |
|---|---|---|
| Hand-eye calibration (#6) | in progress | Port proven on the old capture; fresh run gives 7.6 px and a 3.5° table tilt. Physical setup check pending. |
| IK solve time (#8) | in progress | Measured 1.4 ms median, 12 ms max; issue not closed yet. |
